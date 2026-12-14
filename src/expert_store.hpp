#pragma once
// 2-Tier VRAM + Pinned Host RAM EXL3 Expert Store for Inkling-2-Small (48L x 384 experts, mcg codebook).
// - All suh/svh (0.77 GiB total) live permanently in VRAM.
// - Hot experts (~68 GiB VRAM on RTX PRO 6000) live permanently in VRAM.
// - Remaining experts (~107 GiB on G4 #2's 176 GiB RAM) live in cudaHostAlloc pinned RAM -> ZERO NVMe misses!
// - Supports optional frequency-weighted hot-map placement + live hit-count tracking + async PCIe Gen5 staging!

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "safetensors.hpp"

namespace inkd {

#define INKD_CUDA_CHECK(call)                                                                                 \
    do {                                                                                                      \
        cudaError_t _e = (call);                                                                              \
        if (_e != cudaSuccess) {                                                                              \
            throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(_e) + " at " + __FILE__ + \
                                     ":" + std::to_string(__LINE__));                                         \
        }                                                                                                     \
    } while (0)

constexpr int kNumLayers = 48;
constexpr int kNumExperts = 384;
constexpr int kHidden = 4608;
constexpr int kInter = 2304;
constexpr int kTopK = 8;

inline size_t align128(size_t n) { return (n + 127ull) & ~127ull; }

struct ExpertMeta {
    uint8_t bits_g = 0, bits_u = 0, bits_d = 0;  // 2, 3, or 4
    size_t sz_g = 0, sz_u = 0, sz_d = 0;
    size_t off_g = 0, off_u = 0, off_d = 0;      // offsets inside contiguous expert blob
    size_t total_bytes = 0;
    bool in_vram = false;
    uint8_t* vram_ptr = nullptr;                 // non-null if in_vram
    uint8_t* host_ptr = nullptr;                 // non-null if in pinned RAM
    uint64_t hits = 0;
    float score = 0.0f;                          // EMA-decayed hotness for dynamic SLRU VRAM cache
    uint64_t last_step = 0;
};

struct PendingSwap {
    int e_in = -1;
    int e_out = -1;
    uint8_t* stage_src = nullptr;
    uint8_t* vram_dst = nullptr;
    uint8_t* old_host_in = nullptr;
    uint8_t* new_host_out = nullptr;
    size_t nbytes = 0;
};

constexpr int kMaxSwapsPerLayer = 4;
constexpr int kMaxPrefillWaves = 8;
constexpr int kMaxLookahead = 8;

struct PrefillWave {
    int item_off = 0;
    int item_cnt = 0;
};

struct LayerExperts {
    int layer_idx = 0;
    uint8_t bits_g = 0, bits_u = 0, bits_d = 0;
    size_t expert_blob_bytes = 0;

    // Permanent VRAM tables for all 384 experts of this layer:
    half* d_suh_g = nullptr;   // [384, H]
    half* d_suh_u = nullptr;   // [384, H]
    half* d_svh_g = nullptr;   // [384, I]
    half* d_svh_u = nullptr;   // [384, I]
    half* d_suh_d = nullptr;   // [384, I]
    half* d_svh_d = nullptr;   // [384, H]
    int* d_k2_g = nullptr;     // [384]
    int* d_k2_u = nullptr;     // [384]
    int* d_k2_d = nullptr;     // [384]

    // Permanent VRAM-only device pointer tables (never modified at runtime -> race-free concurrent VRAM pass!)
    int64_t* d_tp_vram_g = nullptr;
    int64_t* d_tp_vram_u = nullptr;
    int64_t* d_tp_vram_d = nullptr;

    // Runtime device pointer tables (updated for staged RAM misses before RAM/combined EXL3 launch):
    int64_t* d_tp_g = nullptr; // [384]
    int64_t* d_tp_u = nullptr; // [384]
    int64_t* d_tp_d = nullptr; // [384]

    // Separate pinned host shadow tables:
    //   h_tp_vram_* : permanent VRAM pointers (mutated ONLY in finish_layer_promotions, read by compute_stream)
    //   h_tp_stage_*: active-step pointers (built ONLY in stage_layer_experts, read by copy_stream -> ZERO RACE!)
    int64_t* h_tp_vram_g = nullptr; // pinned [384]
    int64_t* h_tp_vram_u = nullptr; // pinned [384]
    int64_t* h_tp_vram_d = nullptr; // pinned [384]
    int64_t* h_tp_stage_g = nullptr;// pinned [384]
    int64_t* h_tp_stage_u = nullptr;// pinned [384]
    int64_t* h_tp_stage_d = nullptr;// pinned [384]

    // Per-layer free pinned-RAM slots for zero-memcpy full-duplex D2H eviction swaps!
    uint8_t* free_ram_slots[kMaxSwapsPerLayer] = {};
    uint64_t dyn_step = 0;

    ExpertMeta meta[kNumExperts];
};

struct ExpertStore {
    LayerExperts layers[kNumLayers];

    // Backing slabs (1 per layer for VRAM or chunked slabs, 1 per layer for pinned or pageable host RAM)
    std::vector<uint8_t*> vram_slabs;
    std::vector<uint8_t*> host_slabs;
    std::vector<uint8_t*> host_pageable_slabs;

    // Single auto-sized GPU staging arena (>= max layer RAM bytes -> overflow mathematically impossible!)
    uint8_t* stage_buf = nullptr;
    size_t stage_bytes = 0;

    // Pinned host + device standard-item arrays for race-free VRAM/RAM split overlap AND prompt EXL3!
    // Layout of items: [0 .. 3*nv-1] = VRAM items {e, first, count}, [3*nv .. 3*(nv+nr)-1] = RAM items {e, first, count}
    int* h_pick = nullptr;        // pinned [max_P]
    int* h_items = nullptr;       // pinned [3 * kNumExperts]
    int* h_members = nullptr;     // pinned [max_P]
    int* h_counts = nullptr;      // pinned [3]: [0]=nv, [1]=nr, [2]=nv+nr
    int* d_items = nullptr;       // device [3 * kNumExperts]
    int* d_std_members = nullptr; // device [max_P]
    int* d_counts = nullptr;      // device [3]: [0]=nv, [1]=nr, [2]=nv+nr
    int max_P_alloc = 0;
    int max_items_alloc = 0;

    // Stats
    size_t total_vram_experts = 0;
    size_t total_ram_experts = 0;
    size_t total_vram_bytes = 0;
    size_t total_ram_bytes = 0;
    uint64_t stat_vram_hits = 0;
    uint64_t stat_ram_misses = 0;
    uint64_t stat_h2d_bytes = 0;
    uint64_t stat_swaps = 0;
    uint64_t stat_la_prefetched = 0;
    uint64_t stat_la_hits = 0;

    // Speculative next-layer lookahead staging state (cleared at start of stage_layer_experts for layer l!)
    int la_layer = -1;
    int la_count = 0;
    int la_ids[kMaxLookahead] = {};
    uint8_t* la_ptrs[kMaxLookahead] = {};
    size_t la_soff = 0;

    // Pending full-duplex swaps for current layer + deferred eviction state + pow(0.99, d) LUT!
    PendingSwap pending_swaps[kMaxSwapsPerLayer];
    int n_pending_swaps = 0;
    float pow99_lut[512] = {};
    bool evict_armed = false;
    int evict_layer = -1;
    int evict_nr = 0;
    int evict_active_ram[kNumExperts] = {};
    uint8_t* evict_stage_ptrs[kNumExperts] = {};
    int evict_counts[kNumExperts] = {};

    inline float decay99(uint64_t dt) const {
        return (dt < 512) ? pow99_lut[dt] : std::pow(0.99f, static_cast<float>(dt));
    }

    ~ExpertStore() { cleanup(); }

    void cleanup() {
        for (int l = 0; l < kNumLayers; ++l) {
            auto& ly = layers[l];
            if (ly.d_suh_g) cudaFree(ly.d_suh_g);
            if (ly.d_suh_u) cudaFree(ly.d_suh_u);
            if (ly.d_svh_g) cudaFree(ly.d_svh_g);
            if (ly.d_svh_u) cudaFree(ly.d_svh_u);
            if (ly.d_suh_d) cudaFree(ly.d_suh_d);
            if (ly.d_svh_d) cudaFree(ly.d_svh_d);
            if (ly.d_k2_g) cudaFree(ly.d_k2_g);
            if (ly.d_k2_u) cudaFree(ly.d_k2_u);
            if (ly.d_k2_d) cudaFree(ly.d_k2_d);
            if (ly.d_tp_vram_g) cudaFree(ly.d_tp_vram_g);
            if (ly.d_tp_g) cudaFree(ly.d_tp_g);
            if (ly.h_tp_vram_g) cudaFreeHost(ly.h_tp_vram_g);
            if (ly.h_tp_stage_g) cudaFreeHost(ly.h_tp_stage_g);
            ly = LayerExperts{};
        }
        for (auto* p : vram_slabs) cudaFree(p);
        vram_slabs.clear();
        for (auto* p : host_slabs) cudaFreeHost(p);
        host_slabs.clear();
        for (auto* p : host_pageable_slabs) std::free(p);
        host_pageable_slabs.clear();
        if (stage_buf) { cudaFree(stage_buf); stage_buf = nullptr; }
        if (h_pick) { cudaFreeHost(h_pick); h_pick = nullptr; }
        if (h_items) { cudaFreeHost(h_items); h_items = nullptr; }
        if (h_members) { cudaFreeHost(h_members); h_members = nullptr; }
        if (h_counts) { cudaFreeHost(h_counts); h_counts = nullptr; }
        if (d_items) { cudaFree(d_items); d_items = nullptr; }
        if (d_std_members) { cudaFree(d_std_members); d_std_members = nullptr; }
        if (d_counts) { cudaFree(d_counts); d_counts = nullptr; }
        max_P_alloc = 0;
    }

    // Load optional frequency hot-map (48 * 384 uint64 hit counts) to prioritize hottest experts in VRAM!
    static std::vector<std::pair<uint64_t, int>> build_placement_order(const std::string& hot_map_path) {
        std::vector<uint64_t> scores(kNumLayers * kNumExperts, 0);
        bool loaded_hot = false;
        if (!hot_map_path.empty()) {
            std::ifstream ifs(hot_map_path);
            if (ifs.good()) {
                int l, e;
                uint64_t cnt;
                while (ifs >> l >> e >> cnt) {
                    if (l >= 0 && l < kNumLayers && e >= 0 && e < kNumExperts) {
                        scores[l * kNumExperts + e] = cnt;
                        loaded_hot = true;
                    }
                }
            }
        }
        std::vector<std::pair<uint64_t, int>> order;
        order.reserve(kNumLayers * kNumExperts);
        for (int l = 0; l < kNumLayers; ++l) {
            // Rank experts WITHIN each layer (by calibrated hits if hot-map loaded, else by index)
            // and interleave uniformly across ALL 48 layers -> guarantees equal (~45%) VRAM coverage per layer!
            int ranked[kNumExperts];
            for (int e = 0; e < kNumExperts; ++e) ranked[e] = e;
            if (loaded_hot) {
                std::stable_sort(ranked, ranked + kNumExperts, [&](int a, int b) {
                    return scores[l * kNumExperts + a] > scores[l * kNumExperts + b];
                });
            }
            bool is_333 = (l == 0 || (l >= 30 && l <= 35) || l == 40 || l == 41);
            for (int rank = 0; rank < kNumExperts; ++rank) {
                int e = ranked[rank];
                uint64_t sc = static_cast<uint64_t>(kNumExperts - rank) * 1000ull + (is_333 ? 100ull : 0ull) - static_cast<uint64_t>(l);
                order.push_back({sc, l * kNumExperts + e});
            }
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        return order;
    }

    void load(
        const std::string& model_dir,
        double vram_expert_gib,
        const std::string& hot_map_path = "",
        size_t stage_mib_per_buf = 768,
        int num_threads = 24,
        int max_batch_rows = 1024,
        double pinned_ram_gib = 140.0
    ) {
        auto t0 = std::chrono::steady_clock::now();
        fprintf(stderr, "[inkd-store] Opening 48 EXL3 expert shards from %s (VRAM budget=%.1f GiB)...\n",
                model_dir.c_str(), vram_expert_gib);

        // 1. Open all 48 safetensors headers (no mmap needed; pread is faster & avoids 192 GB VMA page table churn!)
        std::vector<MappedSafetensors> files(kNumLayers);
        for (int l = 0; l < kNumLayers; ++l) {
            char fname[128];
            snprintf(fname, sizeof(fname), "%s/model-experts-%02d.safetensors", model_dir.c_str(), l);
            files[l].open_file(fname, l, /*do_mmap=*/false);
            layers[l].layer_idx = l;
            for (int e = 0; e < kNumExperts; ++e) {
                char kn[160];
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.gate_proj.trellis", l, e);
                const auto& tg = files[l].tensors.at(kn);
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.up_proj.trellis", l, e);
                const auto& tu = files[l].tensors.at(kn);
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.down_proj.trellis", l, e);
                const auto& td = files[l].tensors.at(kn);

                auto& em = layers[l].meta[e];
                em.bits_g = static_cast<uint8_t>(tg.shape[2] / 16);
                em.bits_u = static_cast<uint8_t>(tu.shape[2] / 16);
                em.bits_d = static_cast<uint8_t>(td.shape[2] / 16);
                em.sz_g = tg.nbytes();
                em.sz_u = tu.nbytes();
                em.sz_d = td.nbytes();
                em.off_g = 0;
                em.off_u = align128(em.sz_g);
                em.off_d = align128(em.off_u + em.sz_u);
                em.total_bytes = align128(em.off_d + em.sz_d);
            }
            layers[l].bits_g = layers[l].meta[0].bits_g;
            layers[l].bits_u = layers[l].meta[0].bits_u;
            layers[l].bits_d = layers[l].meta[0].bits_d;
            layers[l].expert_blob_bytes = layers[l].meta[0].total_bytes;
        }

        // 2. Decide VRAM vs Pinned-RAM placement for every (layer, expert)
        const size_t vram_budget = static_cast<size_t>(vram_expert_gib * (1024.0 * 1024.0 * 1024.0));
        auto order = build_placement_order(hot_map_path);
        size_t vram_used = 0;
        std::vector<size_t> layer_vram_bytes(kNumLayers, 0);
        std::vector<size_t> layer_ram_bytes(kNumLayers, 0);
        for (const auto& kv : order) {
            int l = kv.second / kNumExperts;
            int e = kv.second % kNumExperts;
            auto& em = layers[l].meta[e];
            if (vram_used + em.total_bytes <= vram_budget) {
                em.in_vram = true;
                vram_used += em.total_bytes;
                layer_vram_bytes[l] += em.total_bytes;
                total_vram_experts++;
            } else {
                em.in_vram = false;
                layer_ram_bytes[l] += em.total_bytes;
                total_ram_experts++;
            }
        }
        total_vram_bytes = vram_used;
        total_ram_bytes = 0;
        size_t max_layer_ram = 0;
        for (auto b : layer_ram_bytes) {
            total_ram_bytes += b;
            max_layer_ram = std::max(max_layer_ram, b);
        }

        for (int i = 0; i < 512; ++i) pow99_lut[i] = std::pow(0.99f, static_cast<float>(i));
        // 3. Allocate auto-sized staging arena (>= max layer RAM bytes -> zero overflow at ANY prefill chunk!) + standard item helpers
        stage_bytes = std::max<size_t>(stage_mib_per_buf * 1024ull * 1024ull, max_layer_ram);
        INKD_CUDA_CHECK(cudaMalloc(&stage_buf, stage_bytes));
        max_P_alloc = std::max(8192, max_batch_rows * kTopK);
        max_items_alloc = kNumExperts + (max_P_alloc / 64) + 64;
        INKD_CUDA_CHECK(cudaHostAlloc(&h_pick, static_cast<size_t>(max_P_alloc) * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_items, static_cast<size_t>(3 * max_items_alloc) * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_members, static_cast<size_t>(max_P_alloc) * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_counts, 16 * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaMalloc(&d_items, static_cast<size_t>(3 * max_items_alloc) * sizeof(int)));
        INKD_CUDA_CHECK(cudaMalloc(&d_std_members, static_cast<size_t>(max_P_alloc) * sizeof(int)));
        INKD_CUDA_CHECK(cudaMalloc(&d_counts, 16 * sizeof(int)));

        fprintf(stderr,
                "[inkd-store] Placement: %zu/%d experts in VRAM (%.2f GiB, %.1f%%), %zu in Pinned RAM (%.2f GiB), stage=%.2f GiB\n",
                total_vram_experts, kNumLayers * kNumExperts, total_vram_bytes / double(1ull << 30),
                100.0 * total_vram_experts / (kNumLayers * kNumExperts), total_ram_experts,
                total_ram_bytes / double(1ull << 30), stage_bytes / double(1ull << 30));

        // 4. Allocate per-layer VRAM slabs, pinned/pageable RAM slabs, and suh/svh/k2/tp tables on main thread (CUDA allocs)
        const size_t pinned_budget = static_cast<size_t>(std::max(0.0, pinned_ram_gib) * (1024.0 * 1024.0 * 1024.0));
        size_t pinned_used = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            auto& ly = layers[l];
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_suh_g, static_cast<size_t>(kNumExperts) * kHidden * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_suh_u, static_cast<size_t>(kNumExperts) * kHidden * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_svh_g, static_cast<size_t>(kNumExperts) * kInter * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_svh_u, static_cast<size_t>(kNumExperts) * kInter * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_suh_d, static_cast<size_t>(kNumExperts) * kInter * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_svh_d, static_cast<size_t>(kNumExperts) * kHidden * sizeof(half)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_k2_g, kNumExperts * sizeof(int)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_k2_u, kNumExperts * sizeof(int)));
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_k2_d, kNumExperts * sizeof(int)));
            // Contiguous [3, kNumExperts] pointer tables -> 1 single 9KB DMA instead of 3+6 separate cudaMemcpyAsync calls!
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_tp_vram_g, 3 * kNumExperts * sizeof(int64_t)));
            ly.d_tp_vram_u = ly.d_tp_vram_g + kNumExperts;
            ly.d_tp_vram_d = ly.d_tp_vram_g + 2 * kNumExperts;
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_tp_g, 3 * kNumExperts * sizeof(int64_t)));
            ly.d_tp_u = ly.d_tp_g + kNumExperts;
            ly.d_tp_d = ly.d_tp_g + 2 * kNumExperts;
            INKD_CUDA_CHECK(cudaHostAlloc(&ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaHostAllocDefault));
            ly.h_tp_vram_u = ly.h_tp_vram_g + kNumExperts;
            ly.h_tp_vram_d = ly.h_tp_vram_g + 2 * kNumExperts;
            INKD_CUDA_CHECK(cudaHostAlloc(&ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaHostAllocDefault));
            ly.h_tp_stage_u = ly.h_tp_stage_g + kNumExperts;
            ly.h_tp_stage_d = ly.h_tp_stage_g + 2 * kNumExperts;

            uint8_t* vslab = nullptr;
            uint8_t* hslab = nullptr;
            if (layer_vram_bytes[l] > 0) {
                INKD_CUDA_CHECK(cudaMalloc(&vslab, layer_vram_bytes[l]));
                vram_slabs.push_back(vslab);
            }
            if (layer_ram_bytes[l] > 0) {
                // Allocate extra kMaxSwapsPerLayer free RAM slots for zero-memcpy full-duplex D2H swaps!
                size_t alloc_ram = layer_ram_bytes[l] + static_cast<size_t>(kMaxSwapsPerLayer) * ly.expert_blob_bytes;
                if (pinned_used + alloc_ram <= pinned_budget) {
                    INKD_CUDA_CHECK(cudaHostAlloc(&hslab, alloc_ram, cudaHostAllocDefault));
                    host_slabs.push_back(hslab);
                    pinned_used += alloc_ram;
                } else {
                    size_t aligned_sz = (alloc_ram + 4095ull) & ~4095ull;
                    hslab = static_cast<uint8_t*>(std::aligned_alloc(4096, aligned_sz));
                    if (!hslab) throw std::runtime_error("aligned_alloc failed for pageable RAM expert slab");
                    host_pageable_slabs.push_back(hslab);
                }
            }
            size_t voff = 0, hoff = 0;
            for (int e = 0; e < kNumExperts; ++e) {
                auto& em = ly.meta[e];
                if (em.in_vram) {
                    em.vram_ptr = vslab + voff;
                    voff += em.total_bytes;
                    ly.h_tp_vram_g[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_g);
                    ly.h_tp_vram_u[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_u);
                    ly.h_tp_vram_d[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_d);
                } else {
                    em.host_ptr = hslab + hoff;
                    hoff += em.total_bytes;
                    ly.h_tp_vram_g[e] = 0;
                    ly.h_tp_vram_u[e] = 0;
                    ly.h_tp_vram_d[e] = 0;
                }
            }
            if (hslab) {
                for (int s = 0; s < kMaxSwapsPerLayer; ++s) {
                    ly.free_ram_slots[s] = hslab + hoff + static_cast<size_t>(s) * ly.expert_blob_bytes;
                }
            }
        }

        // 5. Parallel sequential-mmap NVMe -> Pinned RAM / VRAM load across all 48 layers!
        std::atomic<int> next_layer{0};
        std::atomic<int> done_layers{0};
        std::vector<std::thread> workers;
        int nt = std::min(std::max(1, num_threads), 12);  // 8-12 sequential mmap streams saturate NVMe RAID-0 cleanly!
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&]() {
                INKD_CUDA_CHECK(cudaSetDevice(0));
                std::vector<half> buf_suh_g(kNumExperts * kHidden);
                std::vector<half> buf_suh_u(kNumExperts * kHidden);
                std::vector<half> buf_svh_g(kNumExperts * kInter);
                std::vector<half> buf_svh_u(kNumExperts * kInter);
                std::vector<half> buf_suh_d(kNumExperts * kInter);
                std::vector<half> buf_svh_d(kNumExperts * kHidden);
                std::vector<int> buf_k2_g(kNumExperts), buf_k2_u(kNumExperts), buf_k2_d(kNumExperts);
                std::vector<uint8_t> tmp_vram_stage;

                while (true) {
                    int l = next_layer.fetch_add(1);
                    if (l >= kNumLayers) break;
                    auto& ly = layers[l];
                    const auto& mf = files[l];

                    // Map shard sequentially for full NVMe bandwidth, then drop page cache right after!
                    void* mp = mmap(nullptr, mf.file_size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
                    if (mp == MAP_FAILED) throw std::runtime_error("mmap failed on " + mf.path);
                    madvise(mp, mf.file_size, MADV_SEQUENTIAL);
                    const uint8_t* base_p = static_cast<const uint8_t*>(mp) + mf.payload_offset;

                    // Assemble VRAM experts into a contiguous host buffer for 1 fast H2D copy per layer
                    size_t vbytes = layer_vram_bytes[l];
                    if (vbytes > tmp_vram_stage.size()) tmp_vram_stage.resize(vbytes);
                    size_t voff = 0;

                    for (int e = 0; e < kNumExperts; ++e) {
                        char kn[160];
                        auto copy_into = [&](const char* proj, const char* kind, void* dst) {
                            snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.%s.%s", l, e, proj, kind);
                            const auto& ti = mf.tensors.at(kn);
                            std::memcpy(dst, base_p + ti.data_begin, ti.nbytes());
                        };
                        copy_into("gate_proj", "suh", buf_suh_g.data() + static_cast<size_t>(e) * kHidden);
                        copy_into("up_proj", "suh", buf_suh_u.data() + static_cast<size_t>(e) * kHidden);
                        copy_into("gate_proj", "svh", buf_svh_g.data() + static_cast<size_t>(e) * kInter);
                        copy_into("up_proj", "svh", buf_svh_u.data() + static_cast<size_t>(e) * kInter);
                        copy_into("down_proj", "suh", buf_suh_d.data() + static_cast<size_t>(e) * kInter);
                        copy_into("down_proj", "svh", buf_svh_d.data() + static_cast<size_t>(e) * kHidden);

                        auto& em = ly.meta[e];
                        buf_k2_g[e] = em.bits_g * 2;
                        buf_k2_u[e] = em.bits_u * 2;
                        buf_k2_d[e] = em.bits_d * 2;

                        uint8_t* dst_base = em.in_vram ? (tmp_vram_stage.data() + voff) : em.host_ptr;
                        copy_into("gate_proj", "trellis", dst_base + em.off_g);
                        copy_into("up_proj", "trellis", dst_base + em.off_u);
                        copy_into("down_proj", "trellis", dst_base + em.off_d);
                        if (em.in_vram) voff += em.total_bytes;
                    }
                    munmap(mp, mf.file_size);
                    posix_fadvise(mf.fd, 0, 0, POSIX_FADV_DONTNEED);

                    // Upload suh/svh/k2/tp and layer's VRAM experts
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_suh_g, buf_suh_g.data(), buf_suh_g.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_suh_u, buf_suh_u.data(), buf_suh_u.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_svh_g, buf_svh_g.data(), buf_svh_g.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_svh_u, buf_svh_u.data(), buf_svh_u.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_suh_d, buf_suh_d.data(), buf_suh_d.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_svh_d, buf_svh_d.data(), buf_svh_d.size() * sizeof(half), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_k2_g, buf_k2_g.data(), kNumExperts * sizeof(int), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_k2_u, buf_k2_u.data(), kNumExperts * sizeof(int), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_k2_d, buf_k2_d.data(), kNumExperts * sizeof(int), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_tp_vram_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice));
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_tp_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice));
                    if (vbytes > 0) {
                        uint8_t* vbase = nullptr;
                        for (int e = 0; e < kNumExperts; ++e) {
                            if (ly.meta[e].in_vram) { vbase = ly.meta[e].vram_ptr; break; }
                        }
                        if (vbase) {
                            INKD_CUDA_CHECK(cudaMemcpy(vbase, tmp_vram_stage.data(), vbytes, cudaMemcpyHostToDevice));
                        }
                    }
                    int d = done_layers.fetch_add(1) + 1;
                    if (d % 8 == 0 || d == kNumLayers) {
                        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        fprintf(stderr, "[inkd-store] Loaded %d/48 expert layers in %.1fs\n", d, dt);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[inkd-store] ALL 48 EXL3 expert layers ready in %.1fs (%.2f GB/s effective)!\n",
                dt, (total_vram_bytes + total_ram_bytes) / (dt * 1e9));
    }

    // Speculatively stage up to `max_la` predicted RAM-tier misses for layer `l` into `stage_buf[0..la_soff)`
    // WHILE `compute_stream` executes layer `l`'s dense+attn+sconv (~340 us of otherwise idle PCIe5 bandwidth!).
    // 100% bit-exact: real router still picks exact experts; lookahead hits skip H2D copy cleanly!
    void start_lookahead_prefetch(
        int l,
        const int* h_la_pick,
        int P,
        int max_la,
        cudaStream_t copy_stream,
        cudaEvent_t down_done_ev
    ) {
        la_layer = l;
        la_count = 0;
        la_soff = 0;
        if (max_la <= 0 || l < 0 || l >= kNumLayers || P <= 0) return;
        if (max_la > kMaxLookahead) max_la = kMaxLookahead;
        auto& ly = layers[l];

        int counts[kNumExperts] = {};
        int ram_cand[kNumExperts];
        int nr = 0;
        for (int p = 0; p < P; ++p) {
            int e = h_la_pick[p];
            if (e < 0 || e >= kNumExperts) continue;
            if (counts[e] == 0 && !ly.meta[e].in_vram) {
                ram_cand[nr++] = e;
            }
            counts[e]++;
        }
        if (nr == 0) return;

        // Sort RAM candidates by vote count descending (ds41d Change 141 RAM-first!)
        if (nr > 1) {
            std::sort(ram_cand, ram_cand + nr, [&](int a, int b) {
                return counts[a] > counts[b];
            });
        }
        int k = std::min(nr, max_la);
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
        size_t soff = 0;
        for (int i = 0; i < k; ++i) {
            int e = ram_cand[i];
            const auto& em = ly.meta[e];
            if (soff + em.total_bytes > stage_bytes) break;
            uint8_t* dst = stage_buf + soff;
            INKD_CUDA_CHECK(cudaMemcpyAsync(dst, em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice, copy_stream));
            la_ids[la_count] = e;
            la_ptrs[la_count] = dst;
            la_count++;
            soff += em.total_bytes;
            stat_h2d_bytes += em.total_bytes;
            stat_la_prefetched++;
        }
        la_soff = soff;
    }

    // Group `d_pick[0..P-1]` directly on host into standard `{e, first, count}` items split cleanly into
    // VRAM hits `[0..nv_items-1]` and RAM misses `[nv_items..nv_items+nr_items-1]`!
    // - Zero-bubble `d_pick` D2H on dedicated `pick_stream` (overlaps GPU `rot_in` on `compute_stream`!).
    // - Prefill (`use_prompt_moe`): LPT widest-first + 6-wave strict FIFO streaming on single `copy_stream` (zero wave contention!).
    // - Decode (`!use_prompt_moe`): Reuses lookahead-staged experts (0 extra bytes!) + Two-Part Split Upload for remaining misses!
    void stage_layer_experts(
        int l,
        const int* d_pick,
        int P,
        cudaStream_t compute_stream,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaStream_t d2h_stream,
        cudaStream_t pick_stream,
        cudaEvent_t pick_ready_ev,
        cudaEvent_t pick_d2h_ev,
        cudaEvent_t down_done_ev,
        cudaEvent_t stage_gu_ready_ev,
        cudaEvent_t ready_event,
        cudaEvent_t d2h_evict_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev,
        bool enable_dyn_cache,
        bool use_prompt_moe,
        int max_item_cnt,
        int& out_n_vram,
        int& out_n_ram,
        int& out_n_vram_pairs,
        int& out_n_ram_pairs,
        int& out_max_bucket,
        PrefillWave* out_waves,
        int& out_n_waves
    ) {
        auto& ly = layers[l];
        out_n_vram = 0;
        out_n_ram = 0;
        out_n_vram_pairs = 0;
        out_n_ram_pairs = 0;
        out_max_bucket = 1;
        out_n_waves = 0;
        n_pending_swaps = 0;
        if (P <= 0) return;
        if (P > max_P_alloc) throw std::runtime_error("P exceeds max_P_alloc in stage_layer_experts");

        // 1. Dedicated pick_stream waits ONLY for topk (pick_ready_ev) while compute_stream already executes rot_in!
        INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, pick_ready_ev, 0));
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_pick, d_pick, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, pick_stream));
        INKD_CUDA_CHECK(cudaEventRecord(pick_d2h_ev, pick_stream));
        INKD_CUDA_CHECK(cudaEventSynchronize(pick_d2h_ev));

        // 2. O(P) counting sort into buckets[0..383] on CPU (< 2 us!)
        int counts[kNumExperts] = {};
        int active_vram[kNumExperts], active_ram[kNumExperts];
        int nv = 0, nr = 0;
        for (int p = 0; p < P; ++p) {
            int e = h_pick[p];
            if (e < 0 || e >= kNumExperts) continue;
            if (counts[e] == 0) {
                auto& em = ly.meta[e];
                em.hits++;
                if (em.in_vram) {
                    stat_vram_hits++;
                    active_vram[nv++] = e;
                } else {
                    stat_ram_misses++;
                    active_ram[nr++] = e;
                }
            }
            counts[e]++;
        }

        // Prefill LPT (ds41d Change 143): widest / heaviest RAM experts first -> overlaps longest compute waves with later DMAs!
        if (use_prompt_moe && nr > 1) {
            std::sort(active_ram, active_ram + nr, [&](int a, int b) {
                return counts[a] > counts[b];
            });
        }

        // Update EMA hotness scores for dynamic SLRU cache (only during decode/MTP where P <= 64)
        const bool do_dyn = enable_dyn_cache && (P <= 64) && (nr > 0) && (ly.free_ram_slots[0] != nullptr);
        if (enable_dyn_cache && P <= 64) {
            ly.dyn_step++;
            const uint64_t step = ly.dyn_step;
            for (int i = 0; i < nv; ++i) {
                auto& em = ly.meta[active_vram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += static_cast<float>(counts[active_vram[i]]);
                em.last_step = step;
            }
            for (int i = 0; i < nr; ++i) {
                auto& em = ly.meta[active_ram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += static_cast<float>(counts[active_ram[i]]);
                em.last_step = step;
            }
        }

        int offsets[kNumExperts];
        int cur_off = 0;
        int max_b = 1;
        int nv_items = 0, nr_items = 0;
        for (int i = 0; i < nv; ++i) {
            int e = active_vram[i];
            offsets[e] = cur_off;
            int rem = counts[e];
            int off = cur_off;
            while (rem > 0) {
                int c = std::min(rem, max_item_cnt);
                h_items[3 * nv_items + 0] = e;
                h_items[3 * nv_items + 1] = off;
                h_items[3 * nv_items + 2] = c;
                nv_items++;
                off += c;
                rem -= c;
                if (c > max_b) max_b = c;
            }
            cur_off += counts[e];
        }
        const int nv_pairs = cur_off;

        // Partition RAM experts into W waves for prefill streaming (1 wave for decode)
        const int n_waves = (use_prompt_moe && nr > 0) ? std::min(kMaxPrefillWaves, nr) : (nr > 0 ? 1 : 0);
        int wave_exp_beg[kMaxPrefillWaves] = {};
        int wave_exp_end[kMaxPrefillWaves] = {};
        for (int w = 0; w < n_waves; ++w) {
            wave_exp_beg[w] = (w * nr) / n_waves;
            wave_exp_end[w] = ((w + 1) * nr) / n_waves;
            int w_item_start = nv_items + nr_items;
            for (int i = wave_exp_beg[w]; i < wave_exp_end[w]; ++i) {
                int e = active_ram[i];
                offsets[e] = cur_off;
                int rem = counts[e];
                int off = cur_off;
                while (rem > 0) {
                    int c = std::min(rem, max_item_cnt);
                    int idx = nv_items + nr_items;
                    h_items[3 * idx + 0] = e;
                    h_items[3 * idx + 1] = off;
                    h_items[3 * idx + 2] = c;
                    nr_items++;
                    off += c;
                    rem -= c;
                    if (c > max_b) max_b = c;
                }
                cur_off += counts[e];
            }
            int w_item_cnt = (nv_items + nr_items) - w_item_start;
            out_waves[w] = {w_item_start, w_item_cnt};
            h_counts[3 + w] = w_item_cnt;
        }
        out_n_waves = n_waves;
        const int nr_pairs = cur_off - nv_pairs;
        if (nv_items + nr_items > max_items_alloc) {
            throw std::runtime_error("Items overflow in stage_layer_experts");
        }
        int cursor[kNumExperts];
        for (int i = 0; i < nv; ++i) cursor[active_vram[i]] = offsets[active_vram[i]];
        for (int i = 0; i < nr; ++i) cursor[active_ram[i]] = offsets[active_ram[i]];
        for (int p = 0; p < P; ++p) {
            int e = h_pick[p];
            if (e >= 0 && e < kNumExperts) {
                h_members[cursor[e]++] = p;
            }
        }
        h_counts[0] = nv_items;
        h_counts[1] = nr_items;
        h_counts[2] = nv_items + nr_items;
        out_n_vram = nv_items;
        out_n_ram = nr_items;
        out_n_vram_pairs = nv_pairs;
        out_n_ram_pairs = nr_pairs;
        out_max_bucket = max_b;

        // 3. Upload items + members + counts on compute_stream (tiny < 12 KB) BEFORE VRAM compute
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_items, h_items, static_cast<size_t>(3 * (nv_items + nr_items)) * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_std_members, h_members, static_cast<size_t>(cur_off) * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_counts, h_counts, 16 * sizeof(int), cudaMemcpyHostToDevice, compute_stream));

        // 4. Concurrently DMA RAM-tier misses into stage_buf using isolated h_tp_stage_* shadow!
        //    For decode, reuse any experts ALREADY staged by speculative lookahead (ZERO duplicate PCIe5 traffic!)
        uint8_t* stage_ptrs[kNumExperts];
        bool from_la[kNumExperts] = {};
        const bool have_la = (!use_prompt_moe) && (la_layer == l) && (la_count > 0);
        size_t soff = have_la ? la_soff : 0;
        if (nr > 0) {
            std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
            for (int i = 0; i < nr; ++i) {
                int e = active_ram[i];
                const auto& em = ly.meta[e];
                uint8_t* dst = nullptr;
                if (have_la) {
                    for (int j = 0; j < la_count; ++j) {
                        if (la_ids[j] == e) {
                            dst = la_ptrs[j];
                            from_la[i] = true;
                            stat_la_hits++;
                            break;
                        }
                    }
                }
                if (!dst) {
                    if (soff + em.total_bytes > stage_bytes) {
                        throw std::runtime_error("Stage buffer overflow (unexpected: stage_bytes < layer_ram_bytes)");
                    }
                    dst = stage_buf + soff;
                    soff += em.total_bytes;
                    stat_h2d_bytes += em.total_bytes;
                }
                stage_ptrs[i] = dst;
                ly.h_tp_stage_g[e] = reinterpret_cast<int64_t>(dst + em.off_g);
                ly.h_tp_stage_u[e] = reinterpret_cast<int64_t>(dst + em.off_u);
                ly.h_tp_stage_d[e] = reinterpret_cast<int64_t>(dst + em.off_d);
            }
            if (!have_la) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
            }
            // Upload ALL 3 pointer tables (g, u, d) in ONE contiguous 9KB DMA before weights land!
            INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));

            if (use_prompt_moe) {
                // Lockstep Dual-Copy-Engine Wave Pipelining (ds41d Change 77 + wave barrier!):
                // Both copy engines saturate 56.2 GB/s INSIDE wave w, while copy_stream2 waits on wave_ready_ev[w-1]
                // so later waves NEVER contend with Wave 0 -> Wave 0 lands in ~160ms & GPU overlaps Waves 0..2!
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
                for (int w = 0; w < n_waves; ++w) {
                    if (w > 0) {
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[w - 1], 0));
                    }
                    for (int i = wave_exp_beg[w]; i < wave_exp_end[w]; ++i) {
                        int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        cudaStream_t cs = ((i - wave_exp_beg[w]) & 1) ? copy_stream2 : copy_stream;
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice, cs));
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(wave_aux_ev[w], copy_stream2));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_aux_ev[w], 0));
                    INKD_CUDA_CHECK(cudaEventRecord(wave_ready_ev[w], copy_stream));
                }
            } else {
                // Decode Lockstep Dual-Copy-Engine Two-Part Split Upload (ds41d Ch 77 + Ch 142!)
                int n_to_copy = 0;
                for (int i = 0; i < nr; ++i) if (!from_la[i]) n_to_copy++;
                if (n_to_copy >= 2) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
                    int idx = 0;
                    for (int i = 0; i < nr; ++i) {
                        if (from_la[i]) continue;
                        int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        cudaStream_t cs = (idx++ & 1) ? copy_stream2 : copy_stream;
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.off_d, cudaMemcpyHostToDevice, cs));
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(wave_aux_ev[0], copy_stream2));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_aux_ev[0], 0));
                    INKD_CUDA_CHECK(cudaEventRecord(stage_gu_ready_ev, copy_stream));

                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, stage_gu_ready_ev, 0));
                    idx = 0;
                    for (int i = 0; i < nr; ++i) {
                        if (from_la[i]) continue;
                        int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        cudaStream_t cs = (idx++ & 1) ? copy_stream2 : copy_stream;
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            stage_ptrs[i] + em.off_d, em.host_ptr + em.off_d,
                            em.total_bytes - em.off_d, cudaMemcpyHostToDevice, cs));
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(wave_aux_ev[1], copy_stream2));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_aux_ev[1], 0));
                    INKD_CUDA_CHECK(cudaEventRecord(ready_event, copy_stream));
                } else {
                    for (int i = 0; i < nr; ++i) {
                        if (from_la[i]) continue;
                        int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.off_d, cudaMemcpyHostToDevice, copy_stream));
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(stage_gu_ready_ev, copy_stream));
                    for (int i = 0; i < nr; ++i) {
                        if (from_la[i]) continue;
                        int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            stage_ptrs[i] + em.off_d, em.host_ptr + em.off_d,
                            em.total_bytes - em.off_d, cudaMemcpyHostToDevice, copy_stream));
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(ready_event, copy_stream));
                }
            }
        }
        // Reset lookahead state after consuming layer l (if nr == 0 and have_la, record down_done_ev on copy_stream cleanly!)
        la_layer = -1;
        la_count = 0;
        la_soff = 0;

        // Arm deferred SLRU eviction so compute_stream launches n_vram EXL3 IMMEDIATELY before CPU victim scan!
        evict_armed = do_dyn;
        if (do_dyn) {
            evict_layer = l;
            evict_nr = nr;
            std::memcpy(evict_active_ram, active_ram, nr * sizeof(int));
            std::memcpy(evict_stage_ptrs, stage_ptrs, nr * sizeof(uint8_t*));
            std::memcpy(evict_counts, counts, sizeof(counts));
        }
    }

    // 5. Deferred full-duplex PCIe5 D2H eviction (runs on CPU while GPU is ALREADY busy executing n_vram EXL3!)
    void start_layer_evictions(int l, cudaStream_t d2h_stream, cudaEvent_t d2h_evict_ev) {
        if (!evict_armed || evict_layer != l) return;
        evict_armed = false;
        auto& ly = layers[l];
        const int nr = evict_nr;
        const uint64_t step = ly.dyn_step;
        bool victim_used[kNumExperts] = {};
        int order[kNumExperts];
        for (int i = 0; i < nr; ++i) order[i] = i;
        std::sort(order, order + nr, [&](int a, int b) {
            return ly.meta[evict_active_ram[a]].score > ly.meta[evict_active_ram[b]].score;
        });
        for (int k = 0; k < nr && n_pending_swaps < kMaxSwapsPerLayer; ++k) {
            int idx_r = order[k];
            int e_in = evict_active_ram[idx_r];
            const float sc_in = ly.meta[e_in].score;
            int best_v = -1;
            float best_sc = 1e30f;
            for (int e = 0; e < kNumExperts; ++e) {
                const auto& em = ly.meta[e];
                if (!em.in_vram || evict_counts[e] > 0 || victim_used[e]) continue;
                float eff = (em.score > 0.0f && step > em.last_step)
                                ? em.score * decay99(step - em.last_step)
                                : em.score;
                if (eff < best_sc) {
                    best_sc = eff;
                    best_v = e;
                    if (eff == 0.0f) break;
                }
            }
            if (best_v < 0) break;
            bool admit = (best_sc == 0.0f) || (sc_in >= 2.0f && best_sc < 0.60f * sc_in);
            if (!admit) continue;

            victim_used[best_v] = true;
            int slot_i = n_pending_swaps++;
            uint8_t* dst_ram = ly.free_ram_slots[slot_i];
            const auto& em_in = ly.meta[e_in];
            const auto& em_out = ly.meta[best_v];
            INKD_CUDA_CHECK(cudaMemcpyAsync(dst_ram, em_out.vram_ptr, em_out.total_bytes, cudaMemcpyDeviceToHost, d2h_stream));
            pending_swaps[slot_i] = {e_in, best_v, evict_stage_ptrs[idx_r], em_out.vram_ptr, em_in.host_ptr, dst_ram, em_in.total_bytes};
        }
        if (n_pending_swaps > 0) {
            INKD_CUDA_CHECK(cudaEventRecord(d2h_evict_ev, d2h_stream));
        }
    }

    // Complete pending promotions on `compute_stream` right after `down` finishes (7 us GPU D2D + pointer swap!).
    void finish_layer_promotions(int l, cudaStream_t compute_stream, cudaEvent_t d2h_evict_ev) {
        if (n_pending_swaps <= 0) return;
        auto& ly = layers[l];
        INKD_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, d2h_evict_ev, 0));
        for (int i = 0; i < n_pending_swaps; ++i) {
            const auto& sw = pending_swaps[i];
            INKD_CUDA_CHECK(cudaMemcpyAsync(sw.vram_dst, sw.stage_src, sw.nbytes, cudaMemcpyDeviceToDevice, compute_stream));
            auto& em_in = ly.meta[sw.e_in];
            auto& em_out = ly.meta[sw.e_out];
            em_in.in_vram = true;
            em_in.vram_ptr = sw.vram_dst;
            em_in.host_ptr = nullptr;
            em_out.in_vram = false;
            em_out.vram_ptr = nullptr;
            em_out.host_ptr = sw.new_host_out;
            ly.free_ram_slots[i] = sw.old_host_in;

            ly.h_tp_vram_g[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_g);
            ly.h_tp_vram_u[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_u);
            ly.h_tp_vram_d[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_d);
            ly.h_tp_vram_g[sw.e_out] = 0;
            ly.h_tp_vram_u[sw.e_out] = 0;
            ly.h_tp_vram_d[sw.e_out] = 0;
            stat_swaps++;
        }
        // 1 contiguous 9KB DMA for permanent VRAM pointer table (d_tp_g is rebuilt whenever nr > 0)
        INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_vram_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, compute_stream));
        n_pending_swaps = 0;
    }

    void dump_hot_map(const std::string& out_path) const {
        std::ofstream ofs(out_path);
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kNumExperts; ++e) {
                ofs << l << " " << e << " " << layers[l].meta[e].hits << "\n";
            }
        }
        fprintf(stderr, "[inkd-store] Dumped expert hit map -> %s\n", out_path.c_str());
    }
};

}  // namespace inkd
