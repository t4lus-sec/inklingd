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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <fstream>
#ifdef __linux__
#include <malloc.h>
#endif
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "inkd_h1.hpp"
#include "safetensors.hpp"
#include "tf_launchers.hpp"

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
    uint8_t bits_g = 0, bits_u = 0, bits_d = 0;  // floor(K2/2) for legacy logs
    uint8_t k2_g = 0, k2_u = 0, k2_d = 0;        // exact 2*bpw: 3 (1.5b), 4 (2b), 6 (3b), 8 (4b)
    size_t sz_g = 0, sz_u = 0, sz_d = 0;
    size_t off_g = 0, off_u = 0, off_d = 0;      // offsets inside contiguous expert blob
    size_t file_off_g = 0, file_off_u = 0, file_off_d = 0;  // absolute file byte offsets for Cold-NVMe pread
    size_t total_bytes = 0;
    bool in_vram = false;
    bool in_ram = false;                         // true if host_ptr != nullptr (pinned or pageable RAM)
    bool host_pinned = false;                    // true if host_ptr points into cudaHostAlloc pinned RAM
    bool host_from_evict = false;                // true if host_ptr points into a reclaimable EvictedHostSlab
    int host_evict_slab_idx = -1;                // index into ExpertStore::evict_host_slabs when host_from_evict
    int vram_chunk = -1;                         // index into ExpertStore::vram_chunks when in_vram
    int vram_slot = -1;                          // slot index inside vram_chunks[vram_chunk]
    int initial_rank = 0;                        // 0..383 hot-map placement rank within layer (0 = hottest)
    uint8_t* vram_ptr = nullptr;                 // non-null if in_vram
    uint8_t* host_ptr = nullptr;                 // non-null if in RAM (nullptr if VRAM or Cold-NVMe)
    uint64_t hits = 0;
    uint64_t token_hits = 0;                     // exact per-token routing count (immune to chunk-size flat bias!)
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
    int pool_idx = -1;
    int pool_slot = -1;
};

constexpr int kMaxSwapsPerLayer = 12;
constexpr int kMaxPrefillWaves = 24;
constexpr int kPrefillTargetWaves = 8;
constexpr size_t kWaveSlotExperts = 20;          // 2-wave ping-pong slot: 20 x 11.39 MiB = 227.8 MiB (~455.6 MiB total; full 40-expert decode stage!)
constexpr size_t kCountsHeaderInts = 48;         // >= 3 + kMaxPrefillWaves (16-int aligned, prevents h_counts[3+w] colliding with h_items)
constexpr int kMaxLookahead = 16;
constexpr int kNvmeBounceSlots = 24;             // 24 x ~11.4 MiB = ~273 MiB pinned bounce ring (only allocated if PageableRAM or ColdNVMe > 0!)
constexpr int kBouncePoolThreads = 8;            // Persistent worker threads for parallel Cold-NVMe pread + PageableRAM DDR5 memcpy
constexpr size_t kDefaultVramChunkBytes = 256ull << 20;  // 256 MiB evictable VRAM expert chunks for dynamic KV lending!

struct VramChunk {
    uint8_t* ptr = nullptr;          // cudaMalloc'd chunk base pointer (nullptr when currently lent/evicted)
    size_t alloc_bytes = 0;          // exact cudaMalloc size = slot_count * slot_bytes
    size_t slot_bytes = 0;           // expert_blob_bytes for owning layer
    int layer_idx = -1;              // owning layer [0..kNumLayers-1]
    int layer_chunk_idx = 0;         // 0 = hottest chunk of layer, higher = colder tail
    int slot_count = 0;              // number of expert slots in this chunk
    std::vector<int> slot_expert;    // [slot_count]: expert id currently occupying slot (-1 if empty)
    bool allocated = false;
};

struct EvictedHostSlab {
    uint8_t* ptr = nullptr;          // cudaHostAlloc or aligned_alloc backing slab for VRAM->RAM eviction
    size_t alloc_bytes = 0;
    bool is_pinned = false;
    int ref_count = 0;               // number of resident experts currently pointing into this slab
};

struct FreePermHostSlot {
    uint8_t* ptr = nullptr;
    bool is_pinned = false;
    size_t nbytes = 0;
};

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

struct SwapPool {
    size_t blob_bytes = 0;
    uint8_t* slab = nullptr;
    uint8_t* slots[kMaxSwapsPerLayer] = {};
};

struct SuperBatch {
    int n_pairs = 0;
    int off16 = 0, cnt16 = 0;
    int off32 = 0, cnt32 = 0;
    int off64 = 0, cnt64 = 0;
    std::vector<int> items;
    std::vector<int> members;
};

struct SuperWavePlan {
    int n_waves = 0;
    std::vector<SuperBatch> vram_batches;
    std::vector<std::vector<SuperBatch>> ram_wave_batches;
};

struct PrefillWave {
    int item_off = 0;
    int item_cnt = 0;
    // 3-tier EXL3 Prompt MoE v2 contiguous sub-ranges inside h_items/d_items:
    //   [off16, off16+cnt16): cnt <= 16 (TPM=16, 4 CTAs/SM)
    //   [off32, off32+cnt32): 17..32    (TPM=32, 3 CTAs/SM)
    //   [off64, off64+cnt64): 33..64    (TPM=64, 2 CTAs/SM)
    int off16 = 0, cnt16 = 0;
    int off32 = 0, cnt32 = 0;
    int off64 = 0, cnt64 = 0;
};

struct LayerExperts {
    int layer_idx = 0;
    int codebook = 1;  // 1=CB_MCG, 2=CB_MUL1
    uint8_t bits_g = 0, bits_u = 0, bits_d = 0;
    uint32_t k2_mask_g = 0, k2_mask_u = 0, k2_mask_d = 0;
    uint32_t vram_k2_mask_g = 0, vram_k2_mask_d = 0;
    size_t expert_blob_bytes = 0;  // max expert total_bytes in this layer (conservative upper bound for stage/wave sizing)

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

    // Shared per-size-class pinned-RAM swap pool index (-1 if non-pinned or swaps disabled -> 0 wasted swap RAM!)
    int swap_pool_idx = -1;
    // ds41d Ch. 83: 1-byte/expert residency bitmap in VRAM (updated atomically on compute_stream during SLRU swaps!)
    uint8_t* d_in_vram = nullptr;   // device [384]: 1 if in VRAM, 0 if RAM/NVMe
    uint8_t* h_in_vram = nullptr;   // pinned [384]: shadow for async H2D update
    bool host_is_pinned = false;
    uint64_t dyn_step = 0;
    std::vector<FreePermHostSlot> free_perm_host_slots;

    ExpertMeta meta[kNumExperts];
};

struct ExpertStore {
    LayerExperts layers[kNumLayers];

    // Evictable fixed-size (~256 MiB) VRAM chunks + legacy vram_slabs (kept for synthetic test compatibility)
    std::vector<VramChunk> vram_chunks;
    std::vector<EvictedHostSlab> evict_host_slabs;
    std::vector<uint8_t*> vram_slabs;
    std::vector<uint8_t*> host_slabs;
    std::vector<uint8_t*> host_pageable_slabs;
    std::vector<SwapPool> swap_pools;

    // Dynamic VRAM lending / reclaim configuration & Cold-NVMe lazy shard metadata
    std::string shard_paths[kNumLayers];
    size_t max_expert_blob_bytes = 0;
    size_t vram_chunk_target_bytes = kDefaultVramChunkBytes;
    size_t safety_headroom_bytes = 0;
    size_t user_vram_cap_bytes = 0;        // 0 = auto/unlimited
    size_t pinned_budget_bytes = 0;
    size_t pinned_used_bytes = 0;
    bool ram_cap_enabled = false;
    size_t ram_cap_bytes = ~static_cast<size_t>(0);
    bool loop_b5_pin_enabled = false;

    // 2-Wave Ping-Pong GPU staging arena (`stage_bytes = 2 * wave_slot_bytes`, ~0.823 GiB vs 2.35 GiB!)
    uint8_t* stage_buf = nullptr;
    size_t stage_bytes = 0;
    size_t wave_slot_bytes = 0;

    // Optional 3rd Cold-NVMe tier state (allocated ONLY when --ram-expert-gib leaves cold tail experts on NVMe!)
    // Uses read-only file-backed `mmap(PROT_READ, MAP_SHARED)` so cold experts run at full DDR5 speed when
    // OS page cache has headroom while remaining 100% clean kernel-reclaimable (ZERO OOM risk!).
    int shard_fd[kNumLayers];
    const uint8_t* shard_mmap[kNumLayers] = {};
    size_t shard_mmap_size[kNumLayers] = {};
    uint8_t* nvme_bounce_buf = nullptr;
    size_t nvme_slot_stride = 0;
    int nvme_bounce_slots = 0;
    int nvme_slot_cursor = 0;
    cudaEvent_t nvme_slot_ev[kNvmeBounceSlots] = {};
    bool nvme_slot_in_flight[kNvmeBounceSlots] = {};

    struct BounceJob {
        const ExpertMeta* em = nullptr;
        const uint8_t* mmap_base = nullptr;
        uint8_t* dst_bounce = nullptr;
        uint8_t* dst_gpu = nullptr;
        int bslot = -1;
        int list_idx = -1;
        int fd = -1;
        int layer = -1;
        int expert = -1;
        std::atomic<int> state{0};  // 0=pending, 1=ok, 2=err
    };

    struct BouncePool {
        std::vector<std::thread> workers;
        std::mutex mu;
        std::condition_variable cv_start;
        BounceJob* cur_jobs = nullptr;
        int cur_n = 0;
        std::atomic<int> next_idx{0};
        std::atomic<int> done_count{0};
        uint64_t gen = 0;
        bool stop = false;

        static void exec_one(BounceJob& j) {
            const auto& em = *j.em;
            if (em.host_ptr) {
                std::memcpy(j.dst_bounce, em.host_ptr, em.total_bytes);
                j.state.store(1, std::memory_order_release);
                return;
            }
            if (j.mmap_base) {
                std::memcpy(j.dst_bounce + em.off_g, j.mmap_base + em.file_off_g, em.sz_g);
                std::memcpy(j.dst_bounce + em.off_u, j.mmap_base + em.file_off_u, em.sz_u);
                std::memcpy(j.dst_bounce + em.off_d, j.mmap_base + em.file_off_d, em.sz_d);
                j.state.store(1, std::memory_order_release);
                return;
            }
            auto pread_exact = [&](size_t foff, void* out, size_t nb) -> bool {
                uint8_t* p = static_cast<uint8_t*>(out);
                size_t rem = nb;
                while (rem > 0) {
                    ssize_t r = ::pread(j.fd, p, rem, static_cast<off_t>(foff));
                    if (r <= 0) return false;
                    p += r;
                    foff += static_cast<size_t>(r);
                    rem -= static_cast<size_t>(r);
                }
                return true;
            };
            bool ok = pread_exact(em.file_off_g, j.dst_bounce + em.off_g, em.sz_g) &&
                      pread_exact(em.file_off_u, j.dst_bounce + em.off_u, em.sz_u) &&
                      pread_exact(em.file_off_d, j.dst_bounce + em.off_d, em.sz_d);
            j.state.store(ok ? 1 : 2, std::memory_order_release);
        }

        void start(int nthreads = kBouncePoolThreads) {
            if (!workers.empty()) return;
            stop = false;
            gen = 0;
            workers.reserve(nthreads);
            for (int t = 0; t < nthreads; ++t) {
                workers.emplace_back([this]() {
                    uint64_t my_gen = 0;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_start.wait(lk, [&]() { return stop || gen > my_gen; });
                            if (stop) return;
                            my_gen = gen;
                        }
                        for (;;) {
                            int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= cur_n) break;
                            exec_one(cur_jobs[idx]);
                            done_count.fetch_add(1, std::memory_order_release);
                        }
                    }
                });
            }
        }

        void dispatch(BounceJob* jobs, int n) {
            if (n <= 0) return;
            for (int i = 0; i < n; ++i) jobs[i].state.store(0, std::memory_order_relaxed);
            if (n == 1 || workers.empty()) {
                for (int i = 0; i < n; ++i) exec_one(jobs[i]);
                done_count.store(n, std::memory_order_release);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_jobs = jobs;
                cur_n = n;
                next_idx.store(0, std::memory_order_relaxed);
                done_count.store(0, std::memory_order_relaxed);
                gen++;
            }
            cv_start.notify_all();
        }

        void wait_all(int n) {
            if (n <= 0 || workers.empty()) return;
            while (done_count.load(std::memory_order_acquire) < n) {
                std::this_thread::yield();
            }
        }

        void shutdown() {
            if (workers.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_all();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
            workers.clear();
        }

        ~BouncePool() { shutdown(); }
    };
    BouncePool bounce_pool;

    // Contiguous pinned host + device metadata slab ([counts | items | members]) -> 1 DMA/layer instead of 3!
    int* h_pick = nullptr;        // pinned [max_P]
    int* h_meta_slab = nullptr;   // pinned contiguous [counts | items | members]
    int* d_meta_slab = nullptr;   // device contiguous [counts | items | members]
    int* h_items = nullptr;       // alias into h_meta_slab
    int* h_members = nullptr;     // alias into h_meta_slab
    int* h_counts = nullptr;      // alias into h_meta_slab
    int* d_items = nullptr;       // alias into d_meta_slab
    int* d_std_members = nullptr; // alias into d_meta_slab
    int* d_counts = nullptr;      // alias into d_meta_slab
    size_t meta_members_off = 0;
    int max_P_alloc = 0;
    int max_items_alloc = 0;

    // ds41d Ch. 83: Host-mapped route packet for zero-sleep spin handoff + GPU route-plan!
    MappedRoutePacket* h_route_pkt = nullptr;  // cudaHostAllocMapped
    MappedRoutePacket* d_route_pkt = nullptr;  // cudaHostGetDevicePointer
    uint64_t route_seq = 0;
    uint64_t stat_gpu_route_layers = 0;
    uint64_t stat_gpu_route_mismatches = 0;

    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    static inline void spin_wait_event(cudaEvent_t ev, int spin_us) {
        if (spin_us > 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
            for (int iter = 0;; ++iter) {
                cudaError_t q = cudaEventQuery(ev);
                if (q == cudaSuccess) return;
                if (q != cudaErrorNotReady) INKD_CUDA_CHECK(q);
                if ((iter & 15) == 15 && std::chrono::steady_clock::now() >= deadline) break;
                cpu_relax();
            }
        }
        INKD_CUDA_CHECK(cudaEventSynchronize(ev));
    }

    inline void spin_wait_route_pkt(uint64_t expected_seq, cudaEvent_t fallback_ev, int spin_us) {
        if (spin_us > 0 && h_route_pkt != nullptr) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
            for (int iter = 0;; ++iter) {
                if (__atomic_load_n(&h_route_pkt->ready_seq, __ATOMIC_ACQUIRE) >= expected_seq) {
                    return;
                }
                if ((iter & 63) == 63 && std::chrono::steady_clock::now() >= deadline) break;
                cpu_relax();
            }
        }
        INKD_CUDA_CHECK(cudaEventSynchronize(fallback_ev));
        if (h_route_pkt != nullptr) {
            (void)__atomic_load_n(&h_route_pkt->ready_seq, __ATOMIC_ACQUIRE);
        }
    }

    // Stats
    size_t total_vram_experts = 0;
    size_t total_ram_experts = 0;
    size_t total_pinned_ram_experts = 0;
    size_t total_pageable_ram_experts = 0;
    size_t total_nvme_experts = 0;
    size_t total_vram_bytes = 0;
    size_t total_ram_bytes = 0;
    size_t total_pinned_ram_bytes = 0;
    size_t total_pageable_ram_bytes = 0;
    size_t total_nvme_bytes = 0;
    size_t total_swap_pool_bytes = 0;
    uint64_t stat_vram_hits = 0;
    uint64_t stat_ram_misses = 0;
    uint64_t stat_h2d_bytes = 0;
    uint64_t stat_swaps = 0;
    uint64_t stat_la_prefetched = 0;
    uint64_t stat_la_hits = 0;
    uint64_t stat_pf_layers = 0;
    uint64_t stat_pf_hits = 0;
    uint64_t stat_nvme_reads = 0;
    uint64_t stat_nvme_bytes = 0;
    uint64_t stat_vram_chunks_evicted = 0;
    uint64_t stat_vram_chunks_reclaimed = 0;
    uint64_t stat_vram_bytes_evicted = 0;
    uint64_t stat_vram_bytes_reclaimed = 0;

    static inline bool is_expert_host_pinned(const LayerExperts& ly, const ExpertMeta& em) {
        (void)ly;
        if (em.host_ptr == nullptr) return false;
        return em.host_pinned;
    }

    // 3-tier VRAM wave descriptor populated by stage_layer_experts when use_prompt_moe
    PrefillWave vram_wave;

    // 2-Wave Ping-Pong Next-Layer Prefill PCIe5 Prefetch state (prefetches Waves 0..1 into Slots 0..1!)
    int pf_layer = -1;
    int pf_n_waves = 0;
    int pf_enqueued = 0;
    int pf_wave_of[kNumExperts];
    uint8_t* pf_ptr_of[kNumExperts] = {};

    // Active 2-Wave Ping-Pong streaming plan for current prefill layer (enqueues Wave w+2 after wave_done_ev[w&1]!)
    int active_wave_layer = -1;
    int active_n_waves = 0;
    int active_enqueued = 0;
    int active_ram_ids[kNumExperts] = {};
    uint8_t* active_ram_ptrs[kNumExperts] = {};
    int active_wave_beg[kMaxPrefillWaves] = {};
    int active_wave_end[kMaxPrefillWaves] = {};

    // Speculative next-layer lookahead staging state (Dual-CE, cleared at end of stage_layer_experts for layer l!)
    int la_layer = -1;
    int la_slot = -1;
    int la_count = 0;
    int la_ids[kMaxLookahead] = {};
    uint8_t* la_ptrs[kMaxLookahead] = {};
    size_t la_soff = 0;
    bool la_used_ce1 = false;
    bool la_used_ce2 = false;
    bool la_gu_only = false;
    bool last_stage_used_pf = false;
    cudaEvent_t la_copy_ev = nullptr;
    cudaEvent_t la_copy_ev2 = nullptr;

    // Inline GPU RAM pointer-table patch (eliminates 9.2 KiB memcpy + 9.2 KiB H2D on copy_stream!)
    RamTpPatch last_ram_tp_patch{};

    // Cross-layer shared SwapPool recycle event (guarantees old_host_in finished H2D before next layer D2H writes it!)
    cudaEvent_t swap_recycle_ev = nullptr;
    bool swap_recycle_armed = false;

    ExpertStore() {
        for (int l = 0; l < kNumLayers; ++l) shard_fd[l] = -1;
        for (int e = 0; e < kNumExperts; ++e) pf_wave_of[e] = -1;
    }

    void ensure_la_events() {
        if (!la_copy_ev) {
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_copy_ev, cudaEventDisableTiming));
        }
        if (!la_copy_ev2) {
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_copy_ev2, cudaEventDisableTiming));
        }
    }

    void ensure_swap_event() {
        if (!swap_recycle_ev) {
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&swap_recycle_ev, cudaEventDisableTiming));
        }
    }

    void init_nvme_bounce(size_t max_blob_bytes) {
        if (nvme_bounce_buf) return;
        nvme_slot_stride = align128(max_blob_bytes);
        nvme_bounce_slots = kNvmeBounceSlots;
        nvme_slot_cursor = 0;
        INKD_CUDA_CHECK(cudaHostAlloc(&nvme_bounce_buf, static_cast<size_t>(nvme_bounce_slots) * nvme_slot_stride, cudaHostAllocDefault));
        for (int s = 0; s < nvme_bounce_slots; ++s) {
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&nvme_slot_ev[s], cudaEventDisableTiming));
            nvme_slot_in_flight[s] = false;
        }
        bounce_pool.start(kBouncePoolThreads);
    }

    inline size_t eff_wave_slot_bytes() const {
        return (wave_slot_bytes > 0) ? wave_slot_bytes : ((stage_bytes / 2ull) & ~127ull);
    }

    inline int compute_prefill_waves(int nr, size_t expert_blob_bytes, int rows = 0) const {
        if (nr <= 0) return 0;
        static const int env_target_w = []() {
            const char* s = std::getenv("INKD_PF_TARGET_WAVES");
            if (s && *s) {
                int v = std::atoi(s);
                if (v >= 2 && v <= kMaxPrefillWaves) return v;
            }
            return 0;  // 0 = adaptive: 8 waves for rows < 1024 (tight prefetch), 5 waves for rows >= 1024 (full slot!)
        }();
        const int target_w = (env_target_w > 0) ? env_target_w : ((rows > 0 && rows < 1024) ? 8 : 5);
        const size_t slot_b = eff_wave_slot_bytes();
        const int cap = static_cast<int>(std::max<size_t>(1, slot_b / std::max<size_t>(1, expert_blob_bytes)));
        const int min_w = (nr + cap - 1) / cap;
        if (min_w > kMaxPrefillWaves) {
            throw std::runtime_error("2-wave ring overflow: min_waves=" + std::to_string(min_w) +
                                     " > kMaxPrefillWaves=" + std::to_string(kMaxPrefillWaves));
        }
        return std::min(kMaxPrefillWaves, std::max(min_w, std::min(target_w, nr)));
    }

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

    static inline void enqueue_h2d_batch(
        void* const* dsts, void* const* srcs, const size_t* sizes, size_t n, cudaStream_t st
    ) {
        if (n == 0) return;
#if CUDART_VERSION >= 12080
        if (n >= 2) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attr.srcLocHint = {cudaMemLocationTypeHost, 0};
            attr.dstLocHint = {cudaMemLocationTypeDevice, 0};
            attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
            size_t attr_idx = 0;
            INKD_CUDA_CHECK(cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &attr_idx, 1, st));
            return;
        }
#endif
        for (size_t i = 0; i < n; ++i) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice, st));
        }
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
            if (ly.d_in_vram) cudaFree(ly.d_in_vram);
            if (ly.h_in_vram) cudaFreeHost(ly.h_in_vram);
            ly = LayerExperts{};
        }
        for (auto& ch : vram_chunks) {
            if (ch.ptr) cudaFree(ch.ptr);
        }
        vram_chunks.clear();
        for (auto& es : evict_host_slabs) {
            if (es.ptr) {
                if (es.is_pinned) cudaFreeHost(es.ptr);
                else std::free(es.ptr);
            }
        }
        evict_host_slabs.clear();
        for (auto* p : vram_slabs) cudaFree(p);
        vram_slabs.clear();
        for (auto* p : host_slabs) cudaFreeHost(p);
        host_slabs.clear();
        for (auto* p : host_pageable_slabs) std::free(p);
        host_pageable_slabs.clear();
        for (auto& sp : swap_pools) {
            if (sp.slab) cudaFreeHost(sp.slab);
        }
        swap_pools.clear();
        total_swap_pool_bytes = 0;
        pinned_used_bytes = 0;
        max_expert_blob_bytes = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            if (shard_mmap[l]) {
                munmap(const_cast<uint8_t*>(shard_mmap[l]), shard_mmap_size[l]);
                shard_mmap[l] = nullptr;
                shard_mmap_size[l] = 0;
            }
            if (shard_fd[l] >= 0) {
                ::close(shard_fd[l]);
                shard_fd[l] = -1;
            }
            shard_paths[l].clear();
        }
        bounce_pool.shutdown();
        if (nvme_bounce_buf) { cudaFreeHost(nvme_bounce_buf); nvme_bounce_buf = nullptr; }
        for (int s = 0; s < kNvmeBounceSlots; ++s) {
            if (nvme_slot_ev[s]) { cudaEventDestroy(nvme_slot_ev[s]); nvme_slot_ev[s] = nullptr; }
            nvme_slot_in_flight[s] = false;
        }
        nvme_slot_stride = 0;
        nvme_bounce_slots = 0;
        nvme_slot_cursor = 0;
        if (stage_buf) { cudaFree(stage_buf); stage_buf = nullptr; }
        stage_bytes = 0;
        wave_slot_bytes = 0;
        if (h_pick) { cudaFreeHost(h_pick); h_pick = nullptr; }
        if (h_meta_slab) { cudaFreeHost(h_meta_slab); h_meta_slab = nullptr; }
        if (d_meta_slab) { cudaFree(d_meta_slab); d_meta_slab = nullptr; }
        if (h_route_pkt) { cudaFreeHost(h_route_pkt); h_route_pkt = nullptr; d_route_pkt = nullptr; }
        route_seq = 0;
        if (la_copy_ev) { cudaEventDestroy(la_copy_ev); la_copy_ev = nullptr; }
        if (la_copy_ev2) { cudaEventDestroy(la_copy_ev2); la_copy_ev2 = nullptr; }
        if (swap_recycle_ev) { cudaEventDestroy(swap_recycle_ev); swap_recycle_ev = nullptr; }
        swap_recycle_armed = false;
        pf_layer = -1;
        pf_n_waves = 0;
        pf_enqueued = 0;
        active_wave_layer = -1;
        active_n_waves = 0;
        active_enqueued = 0;
        la_layer = -1;
        la_slot = -1;
        la_count = 0;
        la_soff = 0;
        la_used_ce1 = false;
        la_used_ce2 = false;
        last_ram_tp_patch.count = 0;
        loop_b5_pin_enabled = false;
        h_items = nullptr;
        h_members = nullptr;
        h_counts = nullptr;
        d_items = nullptr;
        d_std_members = nullptr;
        d_counts = nullptr;
        meta_members_off = 0;
        max_P_alloc = 0;
    }

    // Load optional frequency hot-map (48 * 384 uint64 hit counts) to prioritize hottest experts in VRAM!
    // b5_pin_mode: 0=auto (exact hits/bytes knapsack when hot-map loaded, else full B5 pin), 1=full B5 pin, 2=knapsack
    static std::vector<std::pair<uint64_t, int>> build_placement_order(
        const std::string& hot_map_path,
        bool prioritize_loop_b5 = false,
        const size_t* expert_blob_bytes_all = nullptr,
        int b5_pin_mode = 0
    ) {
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
        const bool use_knapsack = loaded_hot && (expert_blob_bytes_all != nullptr) &&
                                  (b5_pin_mode == 2 || (b5_pin_mode == 0 && prioritize_loop_b5));
        if (use_knapsack) {
            // Detect whether hot-map already contains 2-pass B5 counts (mean B5 hits > 1.25x non-B5 mean hits).
            // If 2-pass calibrated, raw hits/bytes is exact; if legacy 1-pass hot-map, weight B5 by 1.60x.
            double sum_b5 = 0.0, sum_non = 0.0;
            for (int l = 0; l < kNumLayers; ++l) {
                double ls = 0.0;
                for (int e = 0; e < kNumExperts; ++e) ls += static_cast<double>(scores[l * kNumExperts + e]);
                if (l >= 30 && l <= 35) sum_b5 += ls;
                else sum_non += ls;
            }
            const double mean_b5 = sum_b5 / 6.0;
            const double mean_non = std::max(1.0, sum_non / 42.0);
            const double b5_ratio = mean_b5 / mean_non;
            const double b5_extra_mult = (prioritize_loop_b5 && b5_ratio < 1.25) ? 1.60 : 1.0;
            fprintf(stderr, "[inkd-store] Placement mode: exact hits/bytes knapsack (b5_hit_ratio=%.2fx, extra_b5_mult=%.2fx)\n",
                    b5_ratio, b5_extra_mult);
            for (int l = 0; l < kNumLayers; ++l) {
                const double mult = (l >= 30 && l <= 35) ? b5_extra_mult : 1.0;
                for (int e = 0; e < kNumExperts; ++e) {
                    const double bytes_mib = std::max(1.0, static_cast<double>(expert_blob_bytes_all[l * kNumExperts + e]) / (1024.0 * 1024.0));
                    const double util = (static_cast<double>(scores[l * kNumExperts + e]) + 0.5) * mult / bytes_mib;
                    const uint64_t sc = static_cast<uint64_t>(util * 65536.0) * 64ull + static_cast<uint64_t>(kNumLayers - l);
                    order.push_back({sc, l * kNumExperts + e});
                }
            }
        } else {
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
                const uint64_t b5_boost = (prioritize_loop_b5 && l >= 30 && l <= 35) ? (1ull << 60) : 0ull;
                for (int rank = 0; rank < kNumExperts; ++rank) {
                    int e = ranked[rank];
                    uint64_t sc = b5_boost + static_cast<uint64_t>(kNumExperts - rank) * 1000ull + (is_333 ? 100ull : 0ull) - static_cast<uint64_t>(l);
                    order.push_back({sc, l * kNumExperts + e});
                }
            }
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        return order;
    }

    inline int find_swap_pool(size_t blob_bytes) const {
        for (size_t pi = 0; pi < swap_pools.size(); ++pi) {
            if (swap_pools[pi].blob_bytes == blob_bytes) return static_cast<int>(pi);
        }
        return -1;
    }

    inline void refresh_layer_vram_k2_mask(int l) {
        auto& ly = layers[l];
        uint32_t mg = 0u, md = 0u;
        for (int e = 0; e < kNumExperts; ++e) {
            if (ly.meta[e].in_vram) {
                mg |= (1u << ly.meta[e].k2_g);
                md |= (1u << ly.meta[e].k2_d);
            }
        }
        ly.vram_k2_mask_g = mg ? mg : ly.k2_mask_g;
        ly.vram_k2_mask_d = md ? md : ly.k2_mask_d;
    }

    void load(
        const std::string& model_dir,
        double vram_expert_gib,
        const std::string& hot_map_path = "",
        size_t stage_mib_per_buf = 256,
        int num_threads = 24,
        int max_batch_rows = 1024,
        double pinned_ram_gib = 140.0,
        double safety_headroom_gib = 0.60,
        double ram_expert_gib = -1.0,
        bool enable_dyn_cache = true,
        bool prioritize_loop_b5 = false,
        int b5_pin_mode = 0
    ) {
        loop_b5_pin_enabled = prioritize_loop_b5;
        auto t0 = std::chrono::steady_clock::now();
        if (vram_expert_gib <= 0.0) {
            fprintf(stderr, "[inkd-store] Opening 48 EXL3 expert shards from %s (VRAM=auto, headroom=%.2f GiB, ram_cap=%s)...\n",
                    model_dir.c_str(), safety_headroom_gib,
                    (ram_expert_gib < 0.0) ? "unlimited" : (std::to_string(ram_expert_gib) + " GiB").c_str());
        } else {
            fprintf(stderr, "[inkd-store] Opening 48 EXL3 expert shards from %s (VRAM=%.1f GiB, headroom=%.2f GiB, ram_cap=%s)...\n",
                    model_dir.c_str(), vram_expert_gib, safety_headroom_gib,
                    (ram_expert_gib < 0.0) ? "unlimited" : (std::to_string(ram_expert_gib) + " GiB").c_str());
        }

        // 1. Open all 48 safetensors headers (no mmap needed; avoids 192 GB VMA page table churn!)
        std::vector<MappedSafetensors> files(kNumLayers);
        size_t max_expert_blob = 0;
        int cb_mul1_layers = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            char fname[256];
            snprintf(fname, sizeof(fname), "%s/model-experts-%02d.safetensors", model_dir.c_str(), l);
            files[l].open_file(fname, l, /*do_mmap=*/false);
            shard_paths[l] = fname;
            layers[l].layer_idx = l;
            char mul1_key[160];
            snprintf(mul1_key, sizeof(mul1_key), "model.llm.layers.%d.mlp.experts.0.gate_proj.mul1", l);
            layers[l].codebook = (files[l].tensors.count(mul1_key) > 0) ? 2 : 1;
            if (layers[l].codebook == 2) cb_mul1_layers++;
            layers[l].k2_mask_g = 0u;
            layers[l].k2_mask_u = 0u;
            layers[l].k2_mask_d = 0u;
            size_t layer_max_blob = 0;
            for (int e = 0; e < kNumExperts; ++e) {
                char kn[160];
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.gate_proj.trellis", l, e);
                const auto& tg = files[l].tensors.at(kn);
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.up_proj.trellis", l, e);
                const auto& tu = files[l].tensors.at(kn);
                snprintf(kn, sizeof(kn), "model.llm.layers.%d.mlp.experts.%d.down_proj.trellis", l, e);
                const auto& td = files[l].tensors.at(kn);

                auto& em = layers[l].meta[e];
                em.k2_g = static_cast<uint8_t>(tg.shape[2] / 8);
                em.k2_u = static_cast<uint8_t>(tu.shape[2] / 8);
                em.k2_d = static_cast<uint8_t>(td.shape[2] / 8);
                em.bits_g = static_cast<uint8_t>(em.k2_g / 2);
                em.bits_u = static_cast<uint8_t>(em.k2_u / 2);
                em.bits_d = static_cast<uint8_t>(em.k2_d / 2);
                layers[l].k2_mask_g |= (1u << em.k2_g);
                layers[l].k2_mask_u |= (1u << em.k2_u);
                layers[l].k2_mask_d |= (1u << em.k2_d);
                em.sz_g = tg.nbytes();
                em.sz_u = tu.nbytes();
                em.sz_d = td.nbytes();
                em.off_g = 0;
                em.off_u = align128(em.sz_g);
                em.off_d = align128(em.off_u + em.sz_u);
                em.file_off_g = files[l].payload_offset + tg.data_begin;
                em.file_off_u = files[l].payload_offset + tu.data_begin;
                em.file_off_d = files[l].payload_offset + td.data_begin;
                em.total_bytes = align128(em.off_d + em.sz_d);
                layer_max_blob = std::max(layer_max_blob, em.total_bytes);
            }
            layers[l].bits_g = layers[l].meta[0].bits_g;
            layers[l].bits_u = layers[l].meta[0].bits_u;
            layers[l].bits_d = layers[l].meta[0].bits_d;
            layers[l].expert_blob_bytes = layer_max_blob;
            max_expert_blob = std::max(max_expert_blob, layer_max_blob);
        }
        max_expert_blob_bytes = max_expert_blob;

        // 2. Decide 3-tier placement (Chunked VRAM -> Pinned/Pageable RAM -> optional Cold-NVMe) using 2-wave ping-pong stage_buf!
        max_P_alloc = std::max(8192, max_batch_rows * kTopK);
        max_items_alloc = kNumExperts + (max_P_alloc / 64) + 64;
        const size_t fixed_meta_bytes =
            static_cast<size_t>(kNumLayers) * (
                static_cast<size_t>(kNumExperts) * (3ull * kHidden + 3ull * kInter) * sizeof(half) +
                3ull * kNumExperts * sizeof(int) +
                6ull * kNumExperts * sizeof(int64_t) +
                static_cast<size_t>(kNumExperts)) +
            static_cast<size_t>(max_P_alloc + 3 * max_items_alloc + kCountsHeaderInts + 64) * sizeof(int) +
            (64ull << 20);  // 64 MiB CUDA allocator granularity cushion (cuBLAS/Lt pre-warmed before cudaMemGetInfo!)
        const size_t headroom_bytes = static_cast<size_t>(std::max(0.25, safety_headroom_gib) * (1024.0 * 1024.0 * 1024.0));
        safety_headroom_bytes = headroom_bytes;
        size_t free_b_now = 0, total_b_now = 0;
        INKD_CUDA_CHECK(cudaMemGetInfo(&free_b_now, &total_b_now));
        const size_t avail_vram_plus_stage = (free_b_now > fixed_meta_bytes + headroom_bytes)
            ? (free_b_now - fixed_meta_bytes - headroom_bytes) : 0ull;
        const size_t stage_min_bytes = stage_mib_per_buf * 1024ull * 1024ull;
        // 2-wave ping-pong ring: 2 slots x (37 x max_expert_blob) = ~843 MiB (~0.823 GiB vs ~2.35 GiB full-layer!)
        const size_t wave_slot_cap = align128(kWaveSlotExperts * max_expert_blob);
        const size_t ring_stage_bytes = std::max<size_t>(stage_min_bytes, size_t(2) * wave_slot_cap);
        const size_t user_vram_cap = (vram_expert_gib > 0.0)
            ? static_cast<size_t>(vram_expert_gib * (1024.0 * 1024.0 * 1024.0))
            : avail_vram_plus_stage;
        user_vram_cap_bytes = (vram_expert_gib > 0.0) ? user_vram_cap : 0ull;

        std::vector<size_t> expert_blob_bytes_all(kNumLayers * kNumExperts, 0);
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kNumExperts; ++e) {
                expert_blob_bytes_all[l * kNumExperts + e] = layers[l].meta[e].total_bytes;
            }
        }
        auto order = build_placement_order(hot_map_path, prioritize_loop_b5, expert_blob_bytes_all.data(), b5_pin_mode);
        std::vector<size_t> layer_vram_bytes(kNumLayers, 0);
        std::vector<size_t> layer_non_vram_bytes(kNumLayers, 0);
        int layer_rank_cursor[kNumLayers] = {};
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kNumExperts; ++e) {
                auto& em = layers[l].meta[e];
                em.in_vram = false;
                em.in_ram = false;
                em.host_pinned = false;
                em.host_from_evict = false;
                em.host_evict_slab_idx = -1;
                em.vram_chunk = -1;
                em.vram_slot = -1;
                em.vram_ptr = nullptr;
                em.host_ptr = nullptr;
                layer_non_vram_bytes[l] += em.total_bytes;
            }
        }
        for (const auto& kv : order) {
            int l = kv.second / kNumExperts;
            int e = kv.second % kNumExperts;
            layers[l].meta[e].initial_rank = layer_rank_cursor[l]++;
        }
        auto align2m = [](size_t b) -> size_t {
            constexpr size_t k2M = 2ull << 20;
            return (b == 0) ? 0ull : ((b + k2M - 1ull) & ~(k2M - 1ull));
        };
        auto class_chunked_driver_bytes = [&](size_t sb, int cnt) -> size_t {
            if (cnt <= 0) return 0ull;
            const int spc = std::max<int>(1, static_cast<int>(vram_chunk_target_bytes / std::max<size_t>(1, sb)));
            const int full_c = cnt / spc;
            const int rem = cnt % spc;
            return static_cast<size_t>(full_c) * align2m(static_cast<size_t>(spc) * sb) +
                   ((rem > 0) ? align2m(static_cast<size_t>(rem) * sb) : 0ull);
        };
        std::vector<std::pair<size_t, int>> layer_vram_class_cnt[kNumLayers];
        auto get_class_cnt = [&](int l, size_t sb) -> int {
            for (const auto& p : layer_vram_class_cnt[l]) if (p.first == sb) return p.second;
            return 0;
        };
        auto inc_class_cnt = [&](int l, size_t sb) {
            for (auto& p : layer_vram_class_cnt[l]) {
                if (p.first == sb) { p.second++; return; }
            }
            layer_vram_class_cnt[l].push_back({sb, 1});
        };
        size_t vram_used = 0;
        size_t vram_driver_used = 0;
        total_vram_experts = 0;
        int layer_vram_cnt[kNumLayers] = {};
        std::vector<int> vram_rank(kNumLayers * kNumExperts, -1);
        for (const auto& kv : order) {
            int l = kv.second / kNumExperts;
            int e = kv.second % kNumExperts;
            auto& em = layers[l].meta[e];
            size_t cand_vram = vram_used + em.total_bytes;
            if (cand_vram > user_vram_cap) continue;
            const int old_cc = get_class_cnt(l, em.total_bytes);
            size_t old_ld = class_chunked_driver_bytes(em.total_bytes, old_cc);
            size_t new_ld = class_chunked_driver_bytes(em.total_bytes, old_cc + 1);
            size_t cand_driver = vram_driver_used - old_ld + new_ld;
            size_t cand_max_non_vram = 0;
            for (int ll = 0; ll < kNumLayers; ++ll) {
                size_t r = (ll == l) ? (layer_non_vram_bytes[ll] - em.total_bytes) : layer_non_vram_bytes[ll];
                if (r > cand_max_non_vram) cand_max_non_vram = r;
            }
            size_t cand_stage = std::min(std::max(stage_min_bytes, cand_max_non_vram), ring_stage_bytes);
            if (cand_driver + cand_stage <= avail_vram_plus_stage) {
                em.in_vram = true;
                vram_rank[l * kNumExperts + e] = layer_vram_cnt[l]++;
                inc_class_cnt(l, em.total_bytes);
                vram_used = cand_vram;
                vram_driver_used = cand_driver;
                layer_vram_bytes[l] += em.total_bytes;
                layer_non_vram_bytes[l] -= em.total_bytes;
                total_vram_experts++;
            }
        }
        // Seed initial SLRU hotness scores for VRAM experts from placement rank (1.0..3.0) so hot-map
        // experts are NOT evicted on step 1 by one-off cold misses!
        for (int l = 0; l < kNumLayers; ++l) {
            const float denom = static_cast<float>(std::max(1, layer_vram_cnt[l]));
            for (int e = 0; e < kNumExperts; ++e) {
                int r = vram_rank[l * kNumExperts + e];
                layers[l].meta[e].score = (r >= 0) ? (1.0f + 2.0f * (1.0f - static_cast<float>(r) / denom)) : 0.0f;
            }
            refresh_layer_vram_k2_mask(l);
        }

        // Tier 2 (Hot-First Pinned RAM -> Cold-Tail Pageable RAM) vs Tier 3 (optional Cold-NVMe) using global hot-map order!
        const size_t pinned_budget = static_cast<size_t>(std::max(0.0, pinned_ram_gib) * (1024.0 * 1024.0 * 1024.0));
        pinned_budget_bytes = pinned_budget;
        std::vector<size_t> distinct_swap_sizes;
        if (enable_dyn_cache) {
            for (int l = 0; l < kNumLayers; ++l) {
                std::vector<size_t> l_vram_sz, l_ram_sz;
                for (int e = 0; e < kNumExperts; ++e) {
                    const auto& em = layers[l].meta[e];
                    auto& dst_v = em.in_vram ? l_vram_sz : l_ram_sz;
                    if (std::find(dst_v.begin(), dst_v.end(), em.total_bytes) == dst_v.end()) {
                        dst_v.push_back(em.total_bytes);
                    }
                }
                for (size_t sb : l_vram_sz) {
                    if (std::find(l_ram_sz.begin(), l_ram_sz.end(), sb) != l_ram_sz.end() &&
                        std::find(distinct_swap_sizes.begin(), distinct_swap_sizes.end(), sb) == distinct_swap_sizes.end()) {
                        distinct_swap_sizes.push_back(sb);
                    }
                }
            }
        }
        size_t swap_reserve = 0;
        for (size_t sb : distinct_swap_sizes) swap_reserve += static_cast<size_t>(kMaxSwapsPerLayer) * sb;
        const size_t layer_pinned_budget = (pinned_budget > swap_reserve) ? (pinned_budget - swap_reserve) : pinned_budget;

        std::vector<size_t> layer_ram_bytes(kNumLayers, 0);
        std::vector<size_t> layer_pin_ram_bytes(kNumLayers, 0);
        std::vector<size_t> layer_page_ram_bytes(kNumLayers, 0);
        std::vector<int> layer_ram_cnt(kNumLayers, 0);
        std::vector<int> layer_pin_ram_cnt(kNumLayers, 0);
        std::vector<int> layer_page_ram_cnt(kNumLayers, 0);
        std::vector<int> layer_nvme_cnt(kNumLayers, 0);
        total_ram_experts = 0;
        total_ram_bytes = 0;
        total_nvme_experts = 0;
        total_nvme_bytes = 0;
        size_t pinned_planned = 0;
        const bool cap_ram = (ram_expert_gib >= 0.0);
        const size_t local_ram_cap_bytes = cap_ram
            ? static_cast<size_t>(ram_expert_gib * (1024.0 * 1024.0 * 1024.0))
            : ~static_cast<size_t>(0);
        ram_cap_enabled = cap_ram;
        ram_cap_bytes = local_ram_cap_bytes;
        for (const auto& kv : order) {
            int l = kv.second / kNumExperts;
            int e = kv.second % kNumExperts;
            auto& em = layers[l].meta[e];
            if (em.in_vram) continue;
            if (!cap_ram || (total_ram_bytes + em.total_bytes <= local_ram_cap_bytes)) {
                em.in_ram = true;
                layer_ram_bytes[l] += em.total_bytes;
                layer_ram_cnt[l]++;
                total_ram_bytes += em.total_bytes;
                total_ram_experts++;
                if (pinned_planned + em.total_bytes <= layer_pinned_budget) {
                    em.host_pinned = true;
                    pinned_planned += em.total_bytes;
                    layer_pin_ram_bytes[l] += em.total_bytes;
                    layer_pin_ram_cnt[l]++;
                } else {
                    em.host_pinned = false;
                    layer_page_ram_bytes[l] += em.total_bytes;
                    layer_page_ram_cnt[l]++;
                }
            } else {
                em.in_ram = false;
                em.host_pinned = false;
                layer_nvme_cnt[l]++;
                total_nvme_bytes += em.total_bytes;
                total_nvme_experts++;
            }
        }

        total_vram_bytes = vram_used;
        size_t max_layer_non_vram = 0;
        for (auto b : layer_non_vram_bytes) max_layer_non_vram = std::max(max_layer_non_vram, b);

        for (int i = 0; i < 512; ++i) pow99_lut[i] = std::pow(0.99f, static_cast<float>(i));
        // 3. Allocate 2-wave ping-pong staging arena + single contiguous metadata slab ([counts | items | members])
        stage_bytes = std::min(std::max<size_t>(stage_min_bytes, max_layer_non_vram), ring_stage_bytes);
        // Ensure stage_bytes is an exact multiple of 256 so both ping-pong halves are 128B aligned!
        stage_bytes = (stage_bytes + 255ull) & ~255ull;
        wave_slot_bytes = (stage_bytes / 2ull) & ~127ull;
        INKD_CUDA_CHECK(cudaMalloc(&stage_buf, stage_bytes));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_pick, static_cast<size_t>(max_P_alloc) * sizeof(int), cudaHostAllocDefault));
        meta_members_off = (kCountsHeaderInts + static_cast<size_t>(3 * max_items_alloc) + 15ull) & ~15ull;
        const size_t meta_total_ints = meta_members_off + static_cast<size_t>(max_P_alloc);
        INKD_CUDA_CHECK(cudaHostAlloc(&h_meta_slab, meta_total_ints * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaMalloc(&d_meta_slab, meta_total_ints * sizeof(int)));
        h_counts = h_meta_slab;
        h_items = h_meta_slab + kCountsHeaderInts;
        h_members = h_meta_slab + meta_members_off;
        d_counts = d_meta_slab;
        d_items = d_meta_slab + kCountsHeaderInts;
        d_std_members = d_meta_slab + meta_members_off;
        INKD_CUDA_CHECK(cudaHostAlloc(&h_route_pkt, sizeof(MappedRoutePacket), cudaHostAllocMapped));
        std::memset(h_route_pkt, 0, sizeof(MappedRoutePacket));
        INKD_CUDA_CHECK(cudaHostGetDevicePointer(&d_route_pkt, h_route_pkt, 0));
        route_seq = 0;

        if (total_nvme_experts > 0) {
            init_nvme_bounce(max_expert_blob);
        }

        // 4. Allocate evictable fixed-size (~256 MiB) VRAM chunks per layer, hot-first pinned/pageable RAM slabs, and suh/svh/k2/tp tables.
        //    Shared per-size-class SwapPool: allocated ONLY for pinned layers when enable_dyn_cache (0 swap RAM on non-pinned!).
        size_t pinned_used = 0;
        total_pinned_ram_experts = 0;
        total_pageable_ram_experts = 0;
        total_pinned_ram_bytes = 0;
        total_pageable_ram_bytes = 0;
        total_swap_pool_bytes = 0;
        vram_chunks.clear();

        for (int l = 0; l < kNumLayers; ++l) {
            auto& ly = layers[l];
            ly.swap_pool_idx = -1;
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
            INKD_CUDA_CHECK(cudaMalloc(&ly.d_in_vram, kNumExperts * sizeof(uint8_t)));
            INKD_CUDA_CHECK(cudaHostAlloc(&ly.h_in_vram, kNumExperts * sizeof(uint8_t), cudaHostAllocDefault));

            uint8_t* hslab_pin = nullptr;
            uint8_t* hslab_page = nullptr;
            if (layer_pin_ram_bytes[l] > 0) {
                INKD_CUDA_CHECK(cudaHostAlloc(&hslab_pin, layer_pin_ram_bytes[l], cudaHostAllocDefault));
                host_slabs.push_back(hslab_pin);
                pinned_used += layer_pin_ram_bytes[l];
                total_pinned_ram_experts += static_cast<size_t>(layer_pin_ram_cnt[l]);
                total_pinned_ram_bytes += layer_pin_ram_bytes[l];
            }
            if (layer_page_ram_bytes[l] > 0) {
                size_t aligned_sz = (layer_page_ram_bytes[l] + 4095ull) & ~4095ull;
                hslab_page = static_cast<uint8_t*>(std::aligned_alloc(4096, aligned_sz));
                if (!hslab_page) throw std::runtime_error("aligned_alloc failed for pageable RAM expert slab");
                host_pageable_slabs.push_back(hslab_page);
                total_pageable_ram_experts += static_cast<size_t>(layer_page_ram_cnt[l]);
                total_pageable_ram_bytes += layer_page_ram_bytes[l];
            }
            ly.host_is_pinned = (layer_pin_ram_cnt[l] > 0);

            // Pack VRAM experts into ~256 MiB chunks ordered by hot-map initial_rank (chunk 0 = hottest, last chunk = coldest!)
            std::vector<int> vram_exps;
            vram_exps.reserve(static_cast<size_t>(layer_vram_cnt[l]));
            size_t pin_off = 0, page_off = 0;
            for (int e = 0; e < kNumExperts; ++e) {
                auto& em = ly.meta[e];
                if (em.in_vram) {
                    vram_exps.push_back(e);
                } else if (em.in_ram) {
                    if (em.host_pinned) {
                        em.host_ptr = hslab_pin + pin_off;
                        pin_off += em.total_bytes;
                    } else {
                        em.host_ptr = hslab_page + page_off;
                        page_off += em.total_bytes;
                    }
                    em.host_from_evict = false;
                    em.host_evict_slab_idx = -1;
                    ly.h_tp_vram_g[e] = 0;
                    ly.h_tp_vram_u[e] = 0;
                    ly.h_tp_vram_d[e] = 0;
                    ly.h_in_vram[e] = 0u;
                } else {
                    em.host_ptr = nullptr;
                    em.host_pinned = false;
                    em.host_from_evict = false;
                    em.host_evict_slab_idx = -1;
                    ly.h_tp_vram_g[e] = 0;
                    ly.h_tp_vram_u[e] = 0;
                    ly.h_tp_vram_d[e] = 0;
                    ly.h_in_vram[e] = 0u;
                }
            }
            if (!vram_exps.empty()) {
                // Partition VRAM experts by size class (total_bytes) so every VramChunk has 100% uniform slot_bytes!
                std::vector<size_t> sz_classes;
                for (int e : vram_exps) {
                    size_t sb = ly.meta[e].total_bytes;
                    if (std::find(sz_classes.begin(), sz_classes.end(), sb) == sz_classes.end()) sz_classes.push_back(sb);
                }
                std::sort(sz_classes.begin(), sz_classes.end(), std::greater<size_t>());
                int c_idx = 0;
                for (size_t sb : sz_classes) {
                    std::vector<int> cls_exps;
                    for (int e : vram_exps) if (ly.meta[e].total_bytes == sb) cls_exps.push_back(e);
                    std::sort(cls_exps.begin(), cls_exps.end(), [&](int a, int b) {
                        return ly.meta[a].initial_rank < ly.meta[b].initial_rank;
                    });
                    const int spc = std::max<int>(1, static_cast<int>(vram_chunk_target_bytes / std::max<size_t>(1, sb)));
                    for (size_t beg = 0; beg < cls_exps.size(); beg += static_cast<size_t>(spc), ++c_idx) {
                        const size_t end = std::min(cls_exps.size(), beg + static_cast<size_t>(spc));
                        VramChunk ch{};
                        ch.layer_idx = l;
                        ch.layer_chunk_idx = c_idx;
                        ch.slot_bytes = sb;
                        ch.slot_count = static_cast<int>(end - beg);
                        ch.alloc_bytes = static_cast<size_t>(ch.slot_count) * ch.slot_bytes;
                        INKD_CUDA_CHECK(cudaMalloc(&ch.ptr, ch.alloc_bytes));
                        ch.allocated = true;
                        ch.slot_expert.assign(static_cast<size_t>(ch.slot_count), -1);
                        const int global_ci = static_cast<int>(vram_chunks.size());
                        for (int s = 0; s < ch.slot_count; ++s) {
                            const int e = cls_exps[beg + static_cast<size_t>(s)];
                            auto& em = ly.meta[e];
                            em.vram_ptr = ch.ptr + static_cast<size_t>(s) * ch.slot_bytes;
                            em.vram_chunk = global_ci;
                            em.vram_slot = s;
                            ch.slot_expert[static_cast<size_t>(s)] = e;
                            ly.h_tp_vram_g[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_g);
                            ly.h_tp_vram_u[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_u);
                            ly.h_tp_vram_d[e] = reinterpret_cast<int64_t>(em.vram_ptr + em.off_d);
                            ly.h_in_vram[e] = 1u;
                        }
                        vram_chunks.push_back(std::move(ch));
                    }
                }
            }
            // Allocate shared per-size-class SwapPools for every size class present in both VRAM & pinned RAM!
            if (enable_dyn_cache && ly.host_is_pinned && layer_vram_bytes[l] > 0 && layer_ram_bytes[l] > 0) {
                bool any_pool = false;
                for (size_t sb : distinct_swap_sizes) {
                    int pidx = find_swap_pool(sb);
                    if (pidx < 0) {
                        size_t pool_bytes = static_cast<size_t>(kMaxSwapsPerLayer) * sb;
                        if (pinned_used + pool_bytes <= pinned_budget) {
                            SwapPool sp{};
                            sp.blob_bytes = sb;
                            INKD_CUDA_CHECK(cudaHostAlloc(&sp.slab, pool_bytes, cudaHostAllocDefault));
                            for (int s = 0; s < kMaxSwapsPerLayer; ++s) {
                                sp.slots[s] = sp.slab + static_cast<size_t>(s) * sb;
                            }
                            pidx = static_cast<int>(swap_pools.size());
                            swap_pools.push_back(sp);
                            pinned_used += pool_bytes;
                            total_swap_pool_bytes += pool_bytes;
                        }
                    }
                    if (pidx >= 0) any_pool = true;
                }
                ly.swap_pool_idx = any_pool ? 0 : -1;
            }
        }
        if (total_pageable_ram_experts > 0 && !nvme_bounce_buf) {
            init_nvme_bounce(max_expert_blob);
        }
        pinned_used_bytes = pinned_used;

        fprintf(stderr,
                "[inkd-store] Placement (cb=%s): VRAM=%zu/%d (%.2f GiB, %.1f%%, %zu chunks) | PinnedRAM=%zu (%.2f GiB) | "
                "PageableRAM=%zu (%.2f GiB) | ColdNVMe=%zu (%.2f GiB) | stage=%.2f GiB (2-wave ring, slot=%.1f MiB) | "
                "swap_pool=%.1f MiB (%zu classes)\n",
                (cb_mul1_layers == kNumLayers ? "mul1" : (cb_mul1_layers == 0 ? "mcg" : "mixed")),
                total_vram_experts, kNumLayers * kNumExperts, total_vram_bytes / double(1ull << 30),
                100.0 * total_vram_experts / (kNumLayers * kNumExperts), vram_chunks.size(),
                total_pinned_ram_experts, total_pinned_ram_bytes / double(1ull << 30),
                total_pageable_ram_experts, total_pageable_ram_bytes / double(1ull << 30),
                total_nvme_experts, total_nvme_bytes / double(1ull << 30),
                stage_bytes / double(1ull << 30), wave_slot_bytes / double(1ull << 20),
                total_swap_pool_bytes / double(1ull << 20), swap_pools.size());

        // 5. Parallel sequential-mmap NVMe -> Chunked Pinned-Bounce VRAM / RAM load across all 48 layers!
        //    Streams VRAM experts in tiny ~36 MiB bounce chunks/thread (< 450 MiB total vs ~20 GiB peak temp sysRAM!).
        std::atomic<int> next_layer{0};
        std::atomic<int> done_layers{0};
        std::vector<std::thread> workers;
        int nt = std::min(std::max(1, num_threads), 12);  // 8-12 sequential mmap streams saturate NVMe RAID-0 cleanly!
        const size_t bounce_bytes = std::max<size_t>(32ull << 20, 3ull * max_expert_blob);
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
                uint8_t* vram_bounce = nullptr;
                std::vector<uint8_t> vram_bounce_fallback;
                bool bounce_pinned = (cudaHostAlloc(&vram_bounce, bounce_bytes, cudaHostAllocDefault) == cudaSuccess);
                if (!bounce_pinned) {
                    vram_bounce_fallback.resize(bounce_bytes);
                    vram_bounce = vram_bounce_fallback.data();
                }

                while (true) {
                    int l = next_layer.fetch_add(1);
                    if (l >= kNumLayers) break;
                    auto& ly = layers[l];
                    const auto& mf = files[l];

                    // Map shard sequentially for full NVMe bandwidth, then drop page cache right after!
                    void* mp = mmap(nullptr, mf.file_size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
                    if (mp == MAP_FAILED) {
                        if (bounce_pinned) cudaFreeHost(vram_bounce);
                        throw std::runtime_error("mmap failed on " + mf.path);
                    }
                    madvise(mp, mf.file_size, MADV_SEQUENTIAL);
                    const uint8_t* base_p = static_cast<const uint8_t*>(mp) + mf.payload_offset;

                    uint8_t* chunk_vram_dst = nullptr;
                    size_t chunk_used = 0;
                    auto flush_vram = [&]() {
                        if (chunk_used > 0) {
                            INKD_CUDA_CHECK(cudaMemcpy(chunk_vram_dst, vram_bounce, chunk_used, cudaMemcpyHostToDevice));
                            chunk_used = 0;
                            chunk_vram_dst = nullptr;
                        }
                    };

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
                        buf_k2_g[e] = em.k2_g;
                        buf_k2_u[e] = em.k2_u;
                        buf_k2_d[e] = em.k2_d;

                        if (em.in_vram) {
                            if (chunk_used > 0 &&
                                (chunk_vram_dst + chunk_used != em.vram_ptr || chunk_used + em.total_bytes > bounce_bytes)) {
                                flush_vram();
                            }
                            if (chunk_used == 0) chunk_vram_dst = em.vram_ptr;
                            uint8_t* dst_base = vram_bounce + chunk_used;
                            copy_into("gate_proj", "trellis", dst_base + em.off_g);
                            copy_into("up_proj", "trellis", dst_base + em.off_u);
                            copy_into("down_proj", "trellis", dst_base + em.off_d);
                            chunk_used += em.total_bytes;
                        } else if (em.host_ptr != nullptr) {
                            uint8_t* dst_base = em.host_ptr;
                            copy_into("gate_proj", "trellis", dst_base + em.off_g);
                            copy_into("up_proj", "trellis", dst_base + em.off_u);
                            copy_into("down_proj", "trellis", dst_base + em.off_d);
                        }
                        // Cold-NVMe tier (!in_vram && host_ptr == nullptr): skip trellis copy (0 sysRAM!)
                    }
                    flush_vram();
                    munmap(mp, mf.file_size);
#ifdef __linux__
                    posix_fadvise(mf.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

                    // Upload suh/svh/k2/tp tables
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
                    INKD_CUDA_CHECK(cudaMemcpy(ly.d_in_vram, ly.h_in_vram, kNumExperts * sizeof(uint8_t), cudaMemcpyHostToDevice));
                    int d = done_layers.fetch_add(1) + 1;
                    if (d % 8 == 0 || d == kNumLayers) {
                        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        fprintf(stderr, "[inkd-store] Loaded %d/48 expert layers in %.1fs\n", d, dt);
                    }
                }
                if (bounce_pinned) cudaFreeHost(vram_bounce);
            });
        }
        for (auto& w : workers) w.join();

        // Keep shard_fd + read-only MAP_SHARED mmap open ONLY for layers that actually have Cold-NVMe experts!
        for (int l = 0; l < kNumLayers; ++l) {
            if (layer_nvme_cnt[l] > 0) {
                shard_fd[l] = files[l].fd;
                shard_mmap_size[l] = files[l].file_size;
                files[l].fd = -1;
                void* m = mmap(nullptr, shard_mmap_size[l], PROT_READ, MAP_SHARED, shard_fd[l], 0);
                if (m != MAP_FAILED) {
                    shard_mmap[l] = static_cast<const uint8_t*>(m);
#ifdef __linux__
                    madvise(m, shard_mmap_size[l], MADV_NORMAL);
#endif
                }
            }
            files[l].close_and_drop();
        }
        files.clear();
#ifdef __linux__
        malloc_trim(0);
#endif
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[inkd-store] ALL 48 EXL3 expert layers ready in %.1fs (%.2f GB/s effective)!\n",
                dt, (total_vram_bytes + total_ram_bytes) / (dt * 1e9));
    }

    // In-place 3-tier partition of items[3*base_off .. 3*(base_off+cnt)) into [cnt<=16] | [17..32] | [33..64]
    static void partition_wave_tiers(int* items, int base_off, int cnt, PrefillWave& out) {
        out.item_off = base_off;
        out.item_cnt = cnt;
        out.off16 = base_off; out.cnt16 = 0;
        out.off32 = base_off; out.cnt32 = 0;
        out.off64 = base_off; out.cnt64 = 0;
        if (cnt <= 0) return;
        std::vector<int> t16, t32, t64;
        t16.reserve(static_cast<size_t>(cnt) * 3);
        t32.reserve(static_cast<size_t>(cnt) * 3);
        t64.reserve(static_cast<size_t>(cnt) * 3);
        for (int i = 0; i < cnt; ++i) {
            const int idx = 3 * (base_off + i);
            const int e = items[idx], off = items[idx + 1], c = items[idx + 2];
            auto& dst = (c <= 16) ? t16 : ((c <= 32) ? t32 : t64);
            dst.push_back(e); dst.push_back(off); dst.push_back(c);
        }
        int cur = base_off;
        out.off16 = cur; out.cnt16 = static_cast<int>(t16.size()) / 3;
        if (!t16.empty()) std::memcpy(items + 3 * cur, t16.data(), t16.size() * sizeof(int));
        cur += out.cnt16;
        out.off32 = cur; out.cnt32 = static_cast<int>(t32.size()) / 3;
        if (!t32.empty()) std::memcpy(items + 3 * cur, t32.data(), t32.size() * sizeof(int));
        cur += out.cnt32;
        out.off64 = cur; out.cnt64 = static_cast<int>(t64.size()) / 3;
        if (!t64.empty()) std::memcpy(items + 3 * cur, t64.data(), t64.size() * sizeof(int));
    }

    // Read a Cold-NVMe tier expert's 3 trellis slices via pread() into the next free pinned bounce slot (0 persistent sysRAM!).
    uint8_t* read_nvme_expert_to_bounce(int l, int e, int& out_slot) {
        if (!nvme_bounce_buf || nvme_bounce_slots <= 0) {
            throw std::runtime_error("Cold-NVMe expert routed but nvme_bounce_buf not initialized");
        }
        const int fd = shard_fd[l];
        if (fd < 0) {
            throw std::runtime_error("Cold-NVMe expert routed on layer " + std::to_string(l) + " with closed shard_fd");
        }
        const int s = nvme_slot_cursor;
        nvme_slot_cursor = (nvme_slot_cursor + 1) % nvme_bounce_slots;
        if (nvme_slot_in_flight[s]) {
            INKD_CUDA_CHECK(cudaEventSynchronize(nvme_slot_ev[s]));
            nvme_slot_in_flight[s] = false;
        }
        uint8_t* buf = nvme_bounce_buf + static_cast<size_t>(s) * nvme_slot_stride;
        const auto& em = layers[l].meta[e];
        if (shard_mmap[l]) {
            std::memcpy(buf + em.off_g, shard_mmap[l] + em.file_off_g, em.sz_g);
            std::memcpy(buf + em.off_u, shard_mmap[l] + em.file_off_u, em.sz_u);
            std::memcpy(buf + em.off_d, shard_mmap[l] + em.file_off_d, em.sz_d);
        } else {
            auto pread_exact = [&](size_t foff, void* out, size_t nb) {
                uint8_t* p = static_cast<uint8_t*>(out);
                size_t rem = nb;
                while (rem > 0) {
                    ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(foff));
                    if (r <= 0) {
                        throw std::runtime_error("Cold-NVMe pread failed on layer " + std::to_string(l) +
                                                 " expert " + std::to_string(e));
                    }
                    p += r;
                    foff += static_cast<size_t>(r);
                    rem -= static_cast<size_t>(r);
                }
            };
            pread_exact(em.file_off_g, buf + em.off_g, em.sz_g);
            pread_exact(em.file_off_u, buf + em.off_u, em.sz_u);
            pread_exact(em.file_off_d, buf + em.off_d, em.sz_d);
        }
        stat_nvme_reads++;
        stat_nvme_bytes += em.sz_g + em.sz_u + em.sz_d;
        out_slot = s;
        return buf;
    }

    // Copy a PageableRAM expert via fast DDR5 memcpy into the next free pinned bounce slot -> 100% async 55 GB/s PCIe5 DMA!
    uint8_t* copy_pageable_expert_to_bounce(const ExpertMeta& em, int& out_slot) {
        const int s = nvme_slot_cursor;
        nvme_slot_cursor = (nvme_slot_cursor + 1) % nvme_bounce_slots;
        if (nvme_slot_in_flight[s]) {
            INKD_CUDA_CHECK(cudaEventSynchronize(nvme_slot_ev[s]));
            nvme_slot_in_flight[s] = false;
        }
        uint8_t* buf = nvme_bounce_buf + static_cast<size_t>(s) * nvme_slot_stride;
        std::memcpy(buf, em.host_ptr, em.total_bytes);
        out_slot = s;
        return buf;
    }

    // Lockstep Dual-CE H2D enqueue for a single 2-wave ping-pong prefill wave `w` (into slot `w & 1`).
    // Waits on `wait_slot_ev` (both CEs) so slot `w & 1` is guaranteed finished on compute_stream,
    // and waits on `prev_wave_ready_ev` (CE2) so wave `w` never contends with wave `w - 1`!
    void enqueue_prefill_wave_impl(
        int l,
        int w,
        const int* ids,
        uint8_t* const* ptrs,
        int beg,
        int end,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaEvent_t wait_slot_ev,
        cudaEvent_t prev_wave_ready_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev
    ) {
        auto& ly = layers[l];
        if (wait_slot_ev) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wait_slot_ev, 0));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wait_slot_ev, 0));
        }
        if (prev_wave_ready_ev) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, prev_wave_ready_ev, 0));
        }
        // Pass 1: Enqueue ALL pinned-RAM experts via batched CUDA 13.4 cudaMemcpyBatchAsync across Dual-CE streams!
        int ce_idx = 0;
        void *b_dst0[64], *b_src0[64], *b_dst1[64], *b_src1[64];
        size_t b_sz0[64], b_sz1[64];
        size_t nb0 = 0, nb1 = 0;
        for (int i = beg; i < end; ++i) {
            const int e = ids[i];
            const auto& em = ly.meta[e];
            if (em.host_ptr && is_expert_host_pinned(ly, em)) {
                if ((ce_idx++ & 1) == 0) {
                    if (nb0 < 64) { b_dst0[nb0] = ptrs[i]; b_src0[nb0] = em.host_ptr; b_sz0[nb0] = em.total_bytes; nb0++; }
                    else INKD_CUDA_CHECK(cudaMemcpyAsync(ptrs[i], em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice, copy_stream));
                } else {
                    if (nb1 < 64) { b_dst1[nb1] = ptrs[i]; b_src1[nb1] = em.host_ptr; b_sz1[nb1] = em.total_bytes; nb1++; }
                    else INKD_CUDA_CHECK(cudaMemcpyAsync(ptrs[i], em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice, copy_stream2));
                }
                stat_h2d_bytes += em.total_bytes;
            }
        }
        enqueue_h2d_batch(b_dst0, b_src0, b_sz0, nb0, copy_stream);
        enqueue_h2d_batch(b_dst1, b_src1, b_sz1, nb1, copy_stream2);
        // Pass 2: Parallel 8-thread bounce fill for PageableRAM / Cold-NVMe overlapped with Pass-1 PinnedRAM DMAs!
        // Streams each expert onto copy_stream/copy_stream2 the instant its bounce slot completes!
        BounceJob jobs[64];
        int n_jobs = 0;
        for (int i = beg; i < end; ++i) {
            const int e = ids[i];
            const auto& em = ly.meta[e];
            if (em.host_ptr && is_expert_host_pinned(ly, em)) continue;
            if (em.host_ptr && !nvme_bounce_buf) {
                cudaStream_t cs = (ce_idx++ & 1) ? copy_stream2 : copy_stream;
                INKD_CUDA_CHECK(cudaMemcpyAsync(ptrs[i], em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice, cs));
                stat_h2d_bytes += em.total_bytes;
                continue;
            }
            if (!nvme_bounce_buf || nvme_bounce_slots <= 0) {
                throw std::runtime_error("Cold-NVMe expert routed but nvme_bounce_buf not initialized");
            }
            if (!em.host_ptr && shard_fd[l] < 0) {
                throw std::runtime_error("Cold-NVMe expert routed on layer " + std::to_string(l) + " with closed shard_fd");
            }
            const int s = nvme_slot_cursor;
            nvme_slot_cursor = (nvme_slot_cursor + 1) % nvme_bounce_slots;
            if (nvme_slot_in_flight[s]) {
                INKD_CUDA_CHECK(cudaEventSynchronize(nvme_slot_ev[s]));
                nvme_slot_in_flight[s] = false;
            }
            auto& j = jobs[n_jobs++];
            j.em = &em;
            j.mmap_base = em.host_ptr ? nullptr : shard_mmap[l];
            j.dst_bounce = nvme_bounce_buf + static_cast<size_t>(s) * nvme_slot_stride;
            j.dst_gpu = ptrs[i];
            j.bslot = s;
            j.list_idx = i;
            j.fd = shard_fd[l];
            j.layer = l;
            j.expert = e;
            if (!em.host_ptr) {
                stat_nvme_reads++;
                stat_nvme_bytes += em.sz_g + em.sz_u + em.sz_d;
            }
            stat_h2d_bytes += em.total_bytes;
        }
        if (n_jobs > 0) {
            bounce_pool.dispatch(jobs, n_jobs);
            bool enqueued[64] = {};
            int rem_enq = n_jobs;
            int err_idx = -1;
            while (rem_enq > 0) {
                bool progressed = false;
                for (int k = 0; k < n_jobs; ++k) {
                    if (enqueued[k]) continue;
                    const int st_j = jobs[k].state.load(std::memory_order_acquire);
                    if (st_j == 0) continue;
                    enqueued[k] = true;
                    rem_enq--;
                    progressed = true;
                    if (st_j == 2) {
                        if (err_idx < 0) err_idx = k;
                        continue;
                    }
                    cudaStream_t cs = (ce_idx++ & 1) ? copy_stream2 : copy_stream;
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        jobs[k].dst_gpu, jobs[k].dst_bounce, jobs[k].em->total_bytes, cudaMemcpyHostToDevice, cs));
                    INKD_CUDA_CHECK(cudaEventRecord(nvme_slot_ev[jobs[k].bslot], cs));
                    nvme_slot_in_flight[jobs[k].bslot] = true;
                }
                if (!progressed && rem_enq > 0) {
                    std::this_thread::yield();
                }
            }
            bounce_pool.wait_all(n_jobs);
            if (err_idx >= 0) {
                throw std::runtime_error("Cold-NVMe pread failed on layer " + std::to_string(jobs[err_idx].layer) +
                                         " expert " + std::to_string(jobs[err_idx].expert));
            }
        }
        INKD_CUDA_CHECK(cudaEventRecord(wave_aux_ev[w], copy_stream2));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_aux_ev[w], 0));
        INKD_CUDA_CHECK(cudaEventRecord(wave_ready_ev[w], copy_stream));
    }

    // Enqueue Wave `w` (`w >= 2`) into ping-pong slot `w & 1` right after compute_stream records `slot_done_ev` for Wave `w - 2`!
    void plan_and_start_super_layer(
        int l,
        const int* h_pick_super,
        int P_super,
        int max_batch_pairs,
        int max_batch_items,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaEvent_t down_done_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev,
        SuperWavePlan& plan,
        int k_eff = kTopK,
        bool enable_dyn_cache = false,
        int slru_sub_rows = 2048
    ) {
        auto& ly = layers[l];
        plan.n_waves = 0;
        plan.vram_batches.clear();
        plan.ram_wave_batches.clear();

        const bool pf_hit = (pf_layer == l && pf_n_waves > 0 && pf_enqueued > 0);
        if (!pf_hit && pf_layer != -1) {
            if (pf_enqueued > 0) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
            }
            pf_layer = -1; pf_n_waves = 0; pf_enqueued = 0;
        }
        if (la_used_ce1 || la_used_ce2) {
            if (la_used_ce2 && la_copy_ev2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            if (la_used_ce1 && la_copy_ev && copy_stream2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            la_layer = -1; la_count = 0; la_soff = 0; la_used_ce1 = false; la_used_ce2 = false;
        }

        int counts[kNumExperts] = {};
        for (int p = 0; p < P_super; ++p) {
            int e = h_pick_super[p];
            if (e >= 0 && e < kNumExperts) {
                counts[e]++;
                ly.meta[e].token_hits++;
            }
        }
        int active_vram[kNumExperts], active_ram[kNumExperts];
        int nv = 0, nr = 0;
        for (int e = 0; e < kNumExperts; ++e) {
            if (counts[e] <= 0) continue;
            ly.meta[e].hits++;
            if (ly.meta[e].in_vram) { active_vram[nv++] = e; stat_vram_hits++; }
            else { active_ram[nr++] = e; stat_ram_misses++; }
        }
        // Replay exact baseline per-sub-chunk SLRU seeding so post-prefill decode vram_hit% matches baseline!
        if (enable_dyn_cache && ly.host_is_pinned) {
            static const bool env_pf_slru_seed = []() {
                const char* e = std::getenv("INKD_PF_SLRU_SEED");
                return !(e && *e && std::atoi(e) == 0);
            }();
            const int total_rows = P_super / std::max(1, k_eff);
            const int sub_r = std::max(512, slru_sub_rows);
            if (env_pf_slru_seed && total_rows >= 512) {
                const uint64_t step = ly.dyn_step;
                for (int r0 = 0; r0 < total_rows; r0 += sub_r) {
                    const int rc = std::min(sub_r, total_rows - r0);
                    if (rc < 512) break;
                    const int p0 = r0 * k_eff;
                    const int p1 = (r0 + rc) * k_eff;
                    int scnt[kNumExperts] = {};
                    for (int p = p0; p < p1; ++p) {
                        const int e = h_pick_super[p];
                        if (e >= 0 && e < kNumExperts) scnt[e]++;
                    }
                    const float mean_hits = static_cast<float>(p1 - p0) / static_cast<float>(kNumExperts);
                    const float inv_mean = (mean_hits > 0.0f) ? (1.0f / mean_hits) : 0.0f;
                    const float retain = (rc >= 2048) ? 0.70f : 0.85f;
                    for (int e = 0; e < kNumExperts; ++e) {
                        auto& em = ly.meta[e];
                        float cur = (em.score > 0.0f && step > em.last_step) ? (em.score * decay99(step - em.last_step)) : em.score;
                        const float pf_boost = std::min(4.0f, 1.5f * static_cast<float>(scnt[e]) * inv_mean);
                        em.score = cur * retain + pf_boost;
                        em.last_step = step;
                    }
                }
            }
        }

        int exp_off[kNumExperts + 1] = {};
        for (int e = 0; e < kNumExperts; ++e) exp_off[e + 1] = exp_off[e] + counts[e];
        std::vector<int> all_members(static_cast<size_t>(exp_off[kNumExperts]));
        int cursor[kNumExperts];
        std::memcpy(cursor, exp_off, sizeof(cursor));
        for (int p = 0; p < P_super; ++p) {
            int e = h_pick_super[p];
            if (e >= 0 && e < kNumExperts) all_members[cursor[e]++] = p;
        }

        auto pack_batches = [&](const int* exps, int n_exps, std::vector<SuperBatch>& out_batches) {
            struct RawItem { int e, src_off, cnt; };
            std::vector<RawItem> ritems;
            ritems.reserve(static_cast<size_t>(n_exps) * 4);
            for (int i = 0; i < n_exps; ++i) {
                const int e = exps[i];
                const int c = counts[e];
                for (int off = 0; off < c; off += 64) {
                    ritems.push_back(RawItem{e, exp_off[e] + off, std::min(64, c - off)});
                }
            }
            size_t idx = 0;
            while (idx < ritems.size()) {
                std::vector<RawItem> b16, b32, b64;
                int cur_p = 0, cur_it = 0;
                while (idx < ritems.size()) {
                    const auto& ri = ritems[idx];
                    if (cur_it > 0 && (cur_p + ri.cnt > max_batch_pairs || cur_it + 1 > max_batch_items)) break;
                    if (ri.cnt <= 16) b16.push_back(ri);
                    else if (ri.cnt <= 32) b32.push_back(ri);
                    else b64.push_back(ri);
                    cur_p += ri.cnt;
                    cur_it++;
                    idx++;
                }
                SuperBatch sb;
                sb.n_pairs = cur_p;
                sb.items.reserve(static_cast<size_t>(cur_it) * 3);
                sb.members.reserve(static_cast<size_t>(cur_p));
                int moff = 0, ioff = 0;
                auto emit_bucket = [&](const std::vector<RawItem>& b, int& boff, int& bcnt) {
                    boff = ioff;
                    bcnt = static_cast<int>(b.size());
                    for (const auto& ri : b) {
                        sb.items.push_back(ri.e);
                        sb.items.push_back(moff);
                        sb.items.push_back(ri.cnt);
                        sb.members.insert(sb.members.end(),
                            all_members.begin() + ri.src_off,
                            all_members.begin() + ri.src_off + ri.cnt);
                        moff += ri.cnt;
                        ioff++;
                    }
                };
                emit_bucket(b16, sb.off16, sb.cnt16);
                emit_bucket(b32, sb.off32, sb.cnt32);
                emit_bucket(b64, sb.off64, sb.cnt64);
                out_batches.push_back(std::move(sb));
            }
        };

        if (nv > 1) {
            std::sort(active_vram, active_vram + nv, [&](int a, int b) { return counts[a] > counts[b]; });
        }
        if (nv > 0) pack_batches(active_vram, nv, plan.vram_batches);

        if (nr <= 0) {
            if (pf_hit) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
                pf_layer = -1; pf_n_waves = 0; pf_enqueued = 0;
            }
            return;
        }

        if (pf_hit) {
            // Reuse Waves 0..pf_enqueued-1 ALREADY DMA'd into stage_buf during Half A + prev Epilogue!
            bool all_mapped = true;
            for (int i = 0; i < nr; ++i) {
                const int e = active_ram[i];
                if (pf_wave_of[e] < 0 || pf_wave_of[e] >= pf_n_waves || pf_ptr_of[e] == nullptr) {
                    all_mapped = false;
                    break;
                }
            }
            if (all_mapped) {
                const int n_waves = pf_n_waves;
                std::vector<int> w_exps[kMaxPrefillWaves];
                for (int i = 0; i < nr; ++i) {
                    const int e = active_ram[i];
                    w_exps[pf_wave_of[e]].push_back(e);
                }
                plan.n_waves = n_waves;
                plan.ram_wave_batches.resize(static_cast<size_t>(n_waves));
                int pos = 0;
                for (int w = 0; w < n_waves; ++w) {
                    if (w_exps[w].size() > 1) {
                        std::sort(w_exps[w].begin(), w_exps[w].end(), [&](int a, int b) { return counts[a] > counts[b]; });
                    }
                    active_wave_beg[w] = pos;
                    for (int e : w_exps[w]) {
                        active_ram_ids[pos] = e;
                        active_ram_ptrs[pos] = pf_ptr_of[e];
                        pos++;
                    }
                    active_wave_end[w] = pos;
                    if (!w_exps[w].empty()) {
                        pack_batches(w_exps[w].data(), static_cast<int>(w_exps[w].size()), plan.ram_wave_batches[static_cast<size_t>(w)]);
                    }
                }
                active_wave_layer = l;
                active_n_waves = n_waves;
                active_enqueued = pf_enqueued;
                pf_layer = -1; pf_n_waves = 0; pf_enqueued = 0;
                // Enqueue Wave 1 if prefetch only covered Wave 0 and n_waves >= 2
                const int init_w = std::min(2, n_waves);
                for (int w = active_enqueued; w < init_w; ++w) {
                    enqueue_prefill_wave_impl(
                        l, w, active_ram_ids, active_ram_ptrs,
                        active_wave_beg[w], active_wave_end[w],
                        copy_stream, copy_stream2,
                        /*wait_slot_ev=*/nullptr, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
                        wave_ready_ev, wave_aux_ev);
                    active_enqueued++;
                }
                return;
            }
            // Fallback drain if any active expert wasn't mapped
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
            pf_layer = -1; pf_n_waves = 0; pf_enqueued = 0;
        }

        if (nr > 1) {
            std::sort(active_ram, active_ram + nr, [&](int a, int b) {
                const bool ha = (ly.meta[a].host_ptr != nullptr);
                const bool hb = (ly.meta[b].host_ptr != nullptr);
                if (ha != hb) return ha > hb;
                return counts[a] > counts[b];
            });
        }
        const size_t slot_b = eff_wave_slot_bytes();
        int n_waves = 0;
        int wave_beg[kMaxPrefillWaves] = {}, wave_end[kMaxPrefillWaves] = {};
        {
            int cur = 0;
            while (cur < nr) {
                if (n_waves >= kMaxPrefillWaves) {
                    throw std::runtime_error("Super-chunk 2-wave ring overflow (n_waves >= kMaxPrefillWaves)");
                }
                wave_beg[n_waves] = cur;
                size_t used = 0;
                while (cur < nr) {
                    const size_t eb = ly.meta[active_ram[cur]].total_bytes;
                    if (used > 0 && used + eb > slot_b) break;
                    used += eb;
                    cur++;
                }
                wave_end[n_waves] = cur;
                n_waves++;
            }
        }
        plan.n_waves = n_waves;
        plan.ram_wave_batches.resize(static_cast<size_t>(n_waves));
        std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
        for (int w = 0; w < n_waves; ++w) {
            size_t w_soff = static_cast<size_t>(w & 1) * slot_b;
            for (int i = wave_beg[w]; i < wave_end[w]; ++i) {
                const int e = active_ram[i];
                const auto& em = ly.meta[e];
                uint8_t* dst = stage_buf + w_soff;
                w_soff += em.total_bytes;
                ly.h_tp_stage_g[e] = reinterpret_cast<int64_t>(dst + em.off_g);
                ly.h_tp_stage_u[e] = reinterpret_cast<int64_t>(dst + em.off_u);
                ly.h_tp_stage_d[e] = reinterpret_cast<int64_t>(dst + em.off_d);
                active_ram_ids[i] = e;
                active_ram_ptrs[i] = dst;
            }
            active_wave_beg[w] = wave_beg[w];
            active_wave_end[w] = wave_end[w];
            pack_batches(active_ram + wave_beg[w], wave_end[w] - wave_beg[w], plan.ram_wave_batches[static_cast<size_t>(w)]);
        }
        active_wave_layer = l;
        active_n_waves = n_waves;
        active_enqueued = 0;

        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));
        if (copy_stream2 && wave_aux_ev) {
            INKD_CUDA_CHECK(cudaEventRecord(wave_aux_ev[0], copy_stream));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_aux_ev[0], 0));
        }
        const int initial_waves = std::min(2, n_waves);
        for (int w = 0; w < initial_waves; ++w) {
            enqueue_prefill_wave_impl(
                l, w, active_ram_ids, active_ram_ptrs,
                active_wave_beg[w], active_wave_end[w],
                copy_stream, copy_stream2,
                /*wait_slot_ev=*/nullptr, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
                wave_ready_ev, wave_aux_ev);
            active_enqueued++;
        }
    }

    void enqueue_next_prefill_wave(
        int l,
        int w,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaEvent_t slot_done_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev
    ) {
        if (active_wave_layer != l || w < active_enqueued || w >= active_n_waves) return;
        enqueue_prefill_wave_impl(
            l, w, active_ram_ids, active_ram_ptrs,
            active_wave_beg[w], active_wave_end[w],
            copy_stream, copy_stream2,
            slot_done_ev, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
            wave_ready_ev, wave_aux_ev);
        active_enqueued = w + 1;
    }

    // 2-Wave Ping-Pong Next-Layer Prefill PCIe5 Prefetch (~0.82 GiB stage_buf vs 2.35 GiB!):
    // Assigns ping-pong slot pointers (Slot `w & 1`) for ALL non-VRAM experts of layer `l`, uploads `ly.d_tp_g` (9 KB) once,
    // and immediately prefetches ONLY Waves 0..1 (up to 2 slots = ~600..820 MiB = ~11..15 ms of PCIe5 -> hides 100% of
    // Layer `l-1` 2i + Layer `l` 2a..2f + rot_in + VRAM MoE!). Remaining Waves 2..n_waves-1 stream via `enqueue_next_prefill_wave`!
    void cancel_prefill_prefetch(cudaStream_t cs1, cudaStream_t cs2, cudaEvent_t* wave_ready_ev) {
        if (pf_layer != -1 && pf_enqueued > 0) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(cs1, wave_ready_ev[pf_enqueued - 1], 0));
            if (cs2) INKD_CUDA_CHECK(cudaStreamWaitEvent(cs2, wave_ready_ev[pf_enqueued - 1], 0));
        }
        pf_layer = -1;
        pf_n_waves = 0;
        pf_enqueued = 0;
    }

    void start_prefill_layer_prefetch(
        int l,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaEvent_t down_done_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev,
        int max_prefetch_waves = 2,
        int rows_hint = 0
    ) {
        if (pf_layer != -1 && pf_enqueued > 0) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
        }
        pf_layer = -1;
        pf_n_waves = 0;
        pf_enqueued = 0;
        if (la_used_ce1 || la_used_ce2) {
            if (la_used_ce2 && la_copy_ev2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            if (la_used_ce1 && la_copy_ev && copy_stream2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            la_layer = -1;
            la_count = 0;
            la_soff = 0;
            la_used_ce1 = false;
            la_used_ce2 = false;
        }
        if (l < 0 || l >= kNumLayers) return;
        auto& ly = layers[l];
        if (!ly.host_is_pinned) return;  // Never synchronously block CPU on pageable H2D prefill prefetch!

        int ram_all[kNumExperts];
        int nr = 0;
        for (int e = 0; e < kNumExperts; ++e) {
            pf_wave_of[e] = -1;
            pf_ptr_of[e] = nullptr;
            if (!ly.meta[e].in_vram && ly.meta[e].total_bytes > 0) ram_all[nr++] = e;
        }
        if (nr == 0) return;

        // Place pinned-RAM experts strictly before pageable-RAM and Cold-NVMe experts, and hottest experts
        // (by exact `token_hits`, tie-breaking by hot-map `initial_rank`!) in Wave 0 & Wave 1!
        std::stable_sort(ram_all, ram_all + nr, [&](int a, int b) {
            const int ta = is_expert_host_pinned(ly, ly.meta[a]) ? 2 : ((ly.meta[a].host_ptr != nullptr) ? 1 : 0);
            const int tb = is_expert_host_pinned(ly, ly.meta[b]) ? 2 : ((ly.meta[b].host_ptr != nullptr) ? 1 : 0);
            if (ta != tb) return ta > tb;
            if (ly.meta[a].token_hits != ly.meta[b].token_hits) return ly.meta[a].token_hits > ly.meta[b].token_hits;
            return ly.meta[a].initial_rank < ly.meta[b].initial_rank;
        });

        const int n_waves = compute_prefill_waves(nr, ly.expert_blob_bytes, rows_hint);
        const size_t slot_b = eff_wave_slot_bytes();

        // Check how many leading waves (0..min(max_prefetch_waves, n_waves)) are 100% pinned-RAM!
        const int wave_lim = std::min(std::max(1, std::min(2, max_prefetch_waves)), n_waves);
        int to_prefetch = 0;
        for (int w = 0; w < wave_lim; ++w) {
            const int beg = (w * nr) / n_waves;
            const int end = ((w + 1) * nr) / n_waves;
            bool all_pinned = true;
            for (int i = beg; i < end; ++i) {
                if (!is_expert_host_pinned(ly, ly.meta[ram_all[i]])) { all_pinned = false; break; }
            }
            if (!all_pinned) break;
            to_prefetch++;
        }
        if (to_prefetch == 0) return;

        std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
        uint8_t* pf_ptrs[kNumExperts] = {};
        for (int w = 0; w < n_waves; ++w) {
            const int beg = (w * nr) / n_waves;
            const int end = ((w + 1) * nr) / n_waves;
            size_t soff = static_cast<size_t>(w & 1) * slot_b;
            const size_t slot_lim = soff + slot_b;
            for (int i = beg; i < end; ++i) {
                const int e = ram_all[i];
                const auto& em = ly.meta[e];
                if (soff + em.total_bytes > slot_lim) {
                    throw std::runtime_error("2-wave slot overflow in start_prefill_layer_prefetch");
                }
                uint8_t* dst = stage_buf + soff;
                soff += em.total_bytes;
                pf_wave_of[e] = w;
                pf_ptr_of[e] = dst;
                pf_ptrs[i] = dst;
                ly.h_tp_stage_g[e] = reinterpret_cast<int64_t>(dst + em.off_g);
                ly.h_tp_stage_u[e] = reinterpret_cast<int64_t>(dst + em.off_u);
                ly.h_tp_stage_d[e] = reinterpret_cast<int64_t>(dst + em.off_d);
            }
        }

        // Wait ONLY for Layer l-1's RAM down kernel to finish reading stage_buf (both Slot 0 & Slot 1 are now free)!
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
        // Upload Layer l's contiguous 9 KB pointer table (g, u, d) into isolated ly.d_tp_g!
        INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));

        for (int w = 0; w < to_prefetch; ++w) {
            const int beg = (w * nr) / n_waves;
            const int end = ((w + 1) * nr) / n_waves;
            enqueue_prefill_wave_impl(
                l, w, ram_all, pf_ptrs, beg, end,
                copy_stream, copy_stream2,
                /*wait_slot_ev=*/nullptr, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
                wave_ready_ev, wave_aux_ev);
        }

        pf_layer = l;
        pf_n_waves = n_waves;
        pf_enqueued = to_prefetch;
        stat_pf_layers++;
    }

    // Speculatively stage up to `max_la` predicted RAM-tier misses for layer `l` into `stage_buf[0..la_soff)`
    // across BOTH PCIe5 Copy Engines (`copy_stream` even i, `copy_stream2` odd i) WHILE `compute_stream`
    // executes layer `l`'s CUDA-Graphed 2a..2f (~350-450 us of otherwise idle PCIe5 bandwidth!).
    // 100% bit-exact: real router still picks exact experts; lookahead hits skip H2D copy cleanly!
    void start_lookahead_prefetch(
        int l,
        const int* h_la_pick,
        int P,
        int max_la,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaEvent_t down_done_ev,
        int decode_slot = -1,
        cudaEvent_t promo_done_ev = nullptr
    ) {
        // Defensive cross-stream barrier if an earlier lookahead was never consumed before overwriting stage_buf
        if (la_used_ce1 || la_used_ce2) {
            if (la_used_ce2 && la_copy_ev2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            if (la_used_ce1 && la_copy_ev && copy_stream2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
        }
        la_layer = l;
        la_slot = decode_slot;
        la_count = 0;
        la_soff = 0;
        la_used_ce1 = false;
        la_used_ce2 = false;
        la_gu_only = false;
        if (max_la <= 0 || l < 0 || l >= kNumLayers || P <= 0) return;
        if (max_la > kMaxLookahead) max_la = kMaxLookahead;
        auto& ly = layers[l];
        if (!ly.host_is_pinned) return;  // Never synchronously block CPU on pageable H2D lookahead!

        int counts[kNumExperts] = {};
        int ram_cand[kNumExperts];
        int nr = 0;
        for (int p = 0; p < P; ++p) {
            int e = h_la_pick[p];
            if (e < 0 || e >= kNumExperts) continue;
            // Skip VRAM experts, pageable-evict experts, AND Cold-NVMe experts (never block speculative lookahead!)
            if (counts[e] == 0 && !ly.meta[e].in_vram && is_expert_host_pinned(ly, ly.meta[e])) {
                ram_cand[nr++] = e;
            }
            counts[e]++;
            ly.meta[e].token_hits++;
        }
        if (nr == 0) return;

        // Sort RAM candidates by vote count descending (ds41d Change 141 RAM-first!)
        if (nr > 1) {
            std::stable_sort(ram_cand, ram_cand + nr, [&](int a, int b) {
                return counts[a] > counts[b];
            });
        }
        static const int env_la_min_votes = []() {
            const char* s = std::getenv("INKD_LA_MIN_VOTES");
            return (s && *s) ? std::max(1, std::atoi(s)) : 1;
        }();
        static const bool env_la_gu_only = []() {
            const char* s = std::getenv("INKD_LA_GU_ONLY");
            return (s && *s && std::atoi(s) != 0);
        }();
        int nr_filt = 0;
        for (int i = 0; i < nr; ++i) {
            if (counts[ram_cand[i]] >= env_la_min_votes) ram_cand[nr_filt++] = ram_cand[i];
        }
        nr = nr_filt;
        if (nr == 0) return;
        const size_t slot_b = (decode_slot >= 0) ? eff_wave_slot_bytes() : stage_bytes;
        const size_t slot_base_off = (decode_slot >= 0) ? (static_cast<size_t>(decode_slot & 1) * slot_b) : 0;
        // Count total non-VRAM experts in this layer so lookahead + worst-case P misses can NEVER overflow slot!
        size_t layer_non_vram_cnt = 0;
        for (int e = 0; e < kNumExperts; ++e) {
            if (!ly.meta[e].in_vram && ly.meta[e].total_bytes > 0) layer_non_vram_cnt++;
        }
        const int k_cap = std::min(nr, max_la);
        int actual_k = 0;
        size_t check_soff = 0;
        for (int i = 0; i < k_cap; ++i) {
            const auto& em = ly.meta[ram_cand[i]];
            if (check_soff + em.total_bytes > slot_b) break;
            const size_t worst_total_experts = std::min(layer_non_vram_cnt, static_cast<size_t>(actual_k + 1) + static_cast<size_t>(P));
            if (decode_slot < 0 && worst_total_experts * ly.expert_blob_bytes > stage_bytes) break;
            check_soff += em.total_bytes;
            actual_k++;
        }
        if (actual_k == 0) return;

        ensure_la_events();
        // Use 1CE on copy_stream when decode_slot >= 0 (matches 1CE decode pipeline cleanly); 2CE for legacy callers
        const bool use_ce2 = (decode_slot < 0) && (actual_k >= 2) && (copy_stream2 != nullptr) && (copy_stream2 != copy_stream);
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
        if (promo_done_ev) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev, 0));
        }
        if (use_ce2) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
            if (promo_done_ev) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, promo_done_ev, 0));
            }
        }

        size_t soff = 0;
        for (int i = 0; i < actual_k; ++i) {
            int e = ram_cand[i];
            const auto& em = ly.meta[e];
            uint8_t* dst = stage_buf + slot_base_off + soff;
            cudaStream_t cs = (use_ce2 && (i & 1)) ? copy_stream2 : copy_stream;
            const size_t copy_b = env_la_gu_only ? em.off_d : em.total_bytes;
            INKD_CUDA_CHECK(cudaMemcpyAsync(dst, em.host_ptr, copy_b, cudaMemcpyHostToDevice, cs));
            la_ids[la_count] = e;
            la_ptrs[la_count] = dst;
            la_count++;
            soff += em.total_bytes;
            stat_h2d_bytes += copy_b;
            stat_la_prefetched++;
        }
        la_soff = soff;
        la_used_ce1 = true;
        la_gu_only = env_la_gu_only;
        INKD_CUDA_CHECK(cudaEventRecord(la_copy_ev, copy_stream));
        if (use_ce2) {
            la_used_ce2 = true;
            INKD_CUDA_CHECK(cudaEventRecord(la_copy_ev2, copy_stream2));
        }
    }

    // Snapshot VRAM residency across all 48 x 384 experts at step start for exact H1 stopping-time cutoff!
    void snapshot_vram_residency(std::vector<uint8_t>& out) const {
        out.resize(static_cast<size_t>(kNumLayers) * kNumExperts);
        for (int l = 0; l < kNumLayers; ++l) {
            uint8_t* dst = out.data() + static_cast<size_t>(l) * kNumExperts;
            for (int e = 0; e < kNumExperts; ++e) {
                dst[e] = layers[l].meta[e].in_vram ? 1u : 0u;
            }
        }
    }

    // Group `d_pick[0..P-1]` directly on host into standard `{e, first, count}` items split cleanly into
    // VRAM hits `[0..nv_items-1]` and RAM/NVMe misses `[nv_items..nv_items+nr_items-1]`!
    // - Zero-bubble `d_pick` D2H on dedicated `pick_stream` (overlaps GPU `rot_in` on `compute_stream`!).
    // - Prefill (`use_prompt_moe`): 2-Wave Ping-Pong Ring (`~0.82 GiB` stage_buf!) — enqueues Waves 0..1 here,
    //   and caller streams Waves 2..n_waves-1 via `enqueue_next_prefill_wave` gated on `wave_done_ev[w & 1]`!
    // - Decode (`!use_prompt_moe`): Reuses lookahead-staged experts (0 extra bytes!) + Two-Part Split Upload!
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
        int& out_n_waves,
        int moe_spin_us = 0,
        H1StepState* h1_state = nullptr,
        int* io_active_rows = nullptr,
        int decode_slot = -1,
        cudaEvent_t down_done_ev_alt = nullptr,
        cudaEvent_t promo_done_ev0 = nullptr,
        cudaEvent_t promo_done_ev1 = nullptr,
        bool* out_used_full_stage = nullptr,
        bool skip_d_tp_upload = false,
        bool skip_dyn_step_tick = false,
        int top_k = kTopK
    ) {
        auto& ly = layers[l];
        (void)d2h_stream;
        (void)d2h_evict_ev;
        out_n_vram = 0;
        out_n_ram = 0;
        out_n_vram_pairs = 0;
        out_n_ram_pairs = 0;
        out_max_bucket = 1;
        out_n_waves = 0;
        n_pending_swaps = 0;
        last_ram_tp_patch.count = 0;
        if (out_used_full_stage) *out_used_full_stage = false;
        active_wave_layer = -1;
        active_n_waves = 0;
        active_enqueued = 0;
        if (P <= 0) return;
        if (P > max_P_alloc) throw std::runtime_error("P exceeds max_P_alloc in stage_layer_experts");

        // 1. Dedicated pick_stream waits ONLY for topk (pick_ready_ev) while compute_stream already executes rot_in!
        INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, pick_ready_ev, 0));
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_pick, d_pick, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, pick_stream));
        INKD_CUDA_CHECK(cudaEventRecord(pick_d2h_ev, pick_stream));
        spin_wait_event(pick_d2h_ev, (!use_prompt_moe) ? moe_spin_us : std::min(moe_spin_us, 500));

        // 1b. Exact Mid-Forward MTP Verify-Row Cutoff (ds41d Ch. 47, DS41_H1):
        //     Evaluated BEFORE RAM staging so dropped rows' private cold-RAM experts are NEVER DMA'd or computed!
        if (h1_state && h1_state->active && io_active_rows && !use_prompt_moe && *io_active_rows > 1) {
            const int cur_m = *io_active_rows;
            const int cut_m = h1_eval_layer_cut(
                l, kNumLayers, cur_m, top_k, h_pick,
                h1_state->snap.data() + static_cast<size_t>(l) * kNumExperts,
                kNumExperts, h1_state->cfg, h1_state->spent.data());
            if (cut_m < cur_m) {
                h1_state->cuts++;
                h1_state->rows_saved += static_cast<uint64_t>(cur_m - cut_m);
                *io_active_rows = cut_m;
                P = cut_m * top_k;
            }
        }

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
            ly.meta[e].token_hits++;
        }

        // Defensive drain if a stale prefill prefetch exists for a different layer or mode switch
        if (pf_layer != -1 && (!use_prompt_moe || pf_layer != l)) {
            if (pf_enqueued > 0) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
            }
            pf_layer = -1;
            pf_n_waves = 0;
            pf_enqueued = 0;
        }
        const bool have_pf = use_prompt_moe && (pf_layer == l) && (pf_n_waves > 0) && (pf_enqueued > 0);
        last_stage_used_pf = have_pf;

        // Prefill LPT (ds41d Change 143): widest / heaviest RAM experts first -> overlaps longest compute waves with later DMAs!
        // When next-layer prefetch is active (`have_pf`), keep each expert in its prefetched wave (and LPT-sort within each wave)!
        if (use_prompt_moe && nr > 1) {
            if (have_pf) {
                std::sort(active_ram, active_ram + nr, [&](int a, int b) {
                    if (pf_wave_of[a] != pf_wave_of[b]) return pf_wave_of[a] < pf_wave_of[b];
                    return counts[a] > counts[b];
                });
            } else {
                std::sort(active_ram, active_ram + nr, [&](int a, int b) {
                    const bool ha = (ly.meta[a].host_ptr != nullptr);
                    const bool hb = (ly.meta[b].host_ptr != nullptr);
                    if (ha != hb) return ha > hb;
                    return counts[a] > counts[b];
                });
            }
        }

        // Update EMA hotness scores for dynamic SLRU cache (decode/MTP where P <= 64), OR seed SLRU scores from
        // prompt routing counts during large prefill chunks (rows >= 512) so prompt-hot RAM experts admit on Decode Step 1!
        const bool do_dyn = enable_dyn_cache && (P <= 64) && (nr > 0) && ly.host_is_pinned && (ly.swap_pool_idx >= 0);
        if (enable_dyn_cache && P <= 64 && ly.host_is_pinned) {
            if (!skip_dyn_step_tick) ly.dyn_step++;
            const uint64_t step = ly.dyn_step;
            for (int i = 0; i < nv; ++i) {
                auto& em = ly.meta[active_vram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += 1.0f + 0.25f * static_cast<float>(counts[active_vram[i]] - 1);
                em.last_step = step;
            }
            for (int i = 0; i < nr; ++i) {
                auto& em = ly.meta[active_ram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += 1.0f + 0.25f * static_cast<float>(counts[active_ram[i]] - 1);
                em.last_step = step;
            }
        } else if (enable_dyn_cache && use_prompt_moe && ly.host_is_pinned && !skip_dyn_step_tick) {
            static const bool env_pf_slru_seed = []() {
                const char* s = std::getenv("INKD_PF_SLRU_SEED");
                return !(s && *s && std::atoi(s) == 0);
            }();
            const int pf_rows = P / top_k;
            if (env_pf_slru_seed && pf_rows >= 512) {
                const uint64_t step = ly.dyn_step;
                const float mean_hits = static_cast<float>(P) / static_cast<float>(kNumExperts);
                const float inv_mean = (mean_hits > 0.0f) ? (1.0f / mean_hits) : 0.0f;
                const float retain = (pf_rows >= 2048) ? 0.70f : 0.85f;
                for (int e = 0; e < kNumExperts; ++e) {
                    auto& em = ly.meta[e];
                    float cur = (em.score > 0.0f && step > em.last_step) ? (em.score * decay99(step - em.last_step)) : em.score;
                    const float pf_boost = std::min(4.0f, 1.5f * static_cast<float>(counts[e]) * inv_mean);
                    em.score = cur * retain + pf_boost;
                    em.last_step = step;
                }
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
        if (use_prompt_moe) {
            partition_wave_tiers(h_items, 0, nv_items, vram_wave);
        } else {
            vram_wave = PrefillWave{0, nv_items, 0, 0, 0, 0, 0, 0};
        }

        // Partition RAM/NVMe experts into W ping-pong waves fitting strictly inside `wave_slot_bytes` (1 wave for decode)
        const int n_waves = have_pf
            ? ((nr > 0) ? pf_n_waves : pf_enqueued)
            : ((use_prompt_moe && nr > 0) ? compute_prefill_waves(nr, ly.expert_blob_bytes, P / top_k) : (nr > 0 ? 1 : 0));
        int wave_exp_beg[kMaxPrefillWaves] = {};
        int wave_exp_end[kMaxPrefillWaves] = {};
        if (have_pf) {
            int cur_i = 0;
            for (int w = 0; w < n_waves; ++w) {
                wave_exp_beg[w] = cur_i;
                while (cur_i < nr && pf_wave_of[active_ram[cur_i]] == w) ++cur_i;
                wave_exp_end[w] = cur_i;
            }
        } else {
            for (int w = 0; w < n_waves; ++w) {
                wave_exp_beg[w] = (w * nr) / n_waves;
                wave_exp_end[w] = ((w + 1) * nr) / n_waves;
            }
        }
        for (int w = 0; w < n_waves; ++w) {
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
            if (use_prompt_moe) {
                partition_wave_tiers(h_items, w_item_start, w_item_cnt, out_waves[w]);
            } else {
                out_waves[w] = PrefillWave{w_item_start, w_item_cnt, 0, 0, 0, 0, 0, 0};
            }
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

        // 3. Upload counts + items + members in ONE single contiguous DMA on compute_stream (saves 96 DMA submits/step!)
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            d_meta_slab, h_meta_slab,
            (meta_members_off + static_cast<size_t>(cur_off)) * sizeof(int),
            cudaMemcpyHostToDevice, compute_stream));

        // 4. Concurrently DMA RAM/NVMe misses into 2-wave ping-pong stage_buf using isolated h_tp_stage_* shadow!
        uint8_t* stage_ptrs[kNumExperts] = {};
        bool from_la[kNumExperts] = {};
        const bool have_la = (!use_prompt_moe) && (la_layer == l) && (la_count > 0);
        // Defensive cross-stream drain if stale lookahead copies exist from another layer or prefill mode switch
        if (!have_la && (la_used_ce1 || la_used_ce2)) {
            if (la_used_ce2 && la_copy_ev2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            if (la_used_ce1 && la_copy_ev && copy_stream2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            la_layer = -1;
            la_count = 0;
            la_soff = 0;
            la_used_ce1 = false;
            la_used_ce2 = false;
        }
        size_t soff = have_la ? la_soff : 0;
        if (have_pf) {
            // Waves 0..pf_enqueued-1 (up to 2 waves in Slots 0..1) and ly.d_tp_g are ALREADY in flight!
            // Save active wave plan so caller streams remaining Waves 2..n_waves-1 via enqueue_next_prefill_wave!
            stat_pf_hits += nr;
            for (int i = 0; i < nr; ++i) {
                stage_ptrs[i] = pf_ptr_of[active_ram[i]];
                active_ram_ids[i] = active_ram[i];
                active_ram_ptrs[i] = stage_ptrs[i];
            }
            for (int w = 0; w < n_waves; ++w) {
                active_wave_beg[w] = wave_exp_beg[w];
                active_wave_end[w] = wave_exp_end[w];
            }
            active_wave_layer = l;
            active_n_waves = n_waves;
            active_enqueued = pf_enqueued;
            // Ensure Wave 1 is also enqueued into Slot 1 if n_waves >= 2 and prefetch only prefetched Wave 0!
            const int target_initial = std::min(2, n_waves);
            while (active_enqueued < target_initial) {
                const int w = active_enqueued;
                enqueue_prefill_wave_impl(
                    l, w, active_ram_ids, active_ram_ptrs,
                    active_wave_beg[w], active_wave_end[w],
                    copy_stream, copy_stream2,
                    /*wait_slot_ev=*/nullptr, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
                    wave_ready_ev, wave_aux_ev);
                active_enqueued++;
            }
            pf_layer = -1;
            pf_n_waves = 0;
            pf_enqueued = 0;
        } else if (nr > 0) {
            std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
            if (use_prompt_moe) {
                // 2-Wave Ping-Pong Ring layout: Wave w maps into Slot `w & 1` = stage_buf + (w & 1) * wave_slot_bytes!
                const size_t slot_b = eff_wave_slot_bytes();
                for (int w = 0; w < n_waves; ++w) {
                    size_t w_soff = static_cast<size_t>(w & 1) * slot_b;
                    const size_t slot_lim = w_soff + slot_b;
                    for (int i = wave_exp_beg[w]; i < wave_exp_end[w]; ++i) {
                        const int e = active_ram[i];
                        const auto& em = ly.meta[e];
                        if (w_soff + em.total_bytes > slot_lim) {
                            throw std::runtime_error("2-wave slot overflow in stage_layer_experts");
                        }
                        uint8_t* dst = stage_buf + w_soff;
                        w_soff += em.total_bytes;
                        stage_ptrs[i] = dst;
                        ly.h_tp_stage_g[e] = reinterpret_cast<int64_t>(dst + em.off_g);
                        ly.h_tp_stage_u[e] = reinterpret_cast<int64_t>(dst + em.off_u);
                        ly.h_tp_stage_d[e] = reinterpret_cast<int64_t>(dst + em.off_d);
                        active_ram_ids[i] = e;
                        active_ram_ptrs[i] = dst;
                    }
                    active_wave_beg[w] = wave_exp_beg[w];
                    active_wave_end[w] = wave_exp_end[w];
                }
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev, 0));
                INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));

                // Enqueue ONLY initial 2 waves (Slots 0 & 1); Waves 2..n_waves-1 enqueue after wave_done_ev[w & 1]!
                const int initial_enq = std::min(2, n_waves);
                for (int w = 0; w < initial_enq; ++w) {
                    enqueue_prefill_wave_impl(
                        l, w, active_ram_ids, active_ram_ptrs,
                        active_wave_beg[w], active_wave_end[w],
                        copy_stream, copy_stream2,
                        /*wait_slot_ev=*/nullptr, (w > 0) ? wave_ready_ev[w - 1] : nullptr,
                        wave_ready_ev, wave_aux_ev);
                }
                active_wave_layer = l;
                active_n_waves = n_waves;
                active_enqueued = initial_enq;
            } else {
                // Decode path (rows <= 8, P <= 64): 2-slot ping-pong stage_buf + 1CE pure-sequential gu->dn + inline GPU patch!
                const size_t slot_b = eff_wave_slot_bytes();
                const bool can_la_reuse = have_la && (decode_slot < 0 || la_slot == decode_slot);
                size_t miss_bytes = 0;
                for (int i = 0; i < nr; ++i) {
                    int e = active_ram[i];
                    bool hit_la = false;
                    if (can_la_reuse) {
                        for (int j = 0; j < la_count; ++j) if (la_ids[j] == e) { hit_la = true; break; }
                    }
                    if (!hit_la) miss_bytes += ly.meta[e].total_bytes;
                }
                const bool use_pingpong = (decode_slot >= 0) && (((can_la_reuse ? la_soff : 0) + miss_bytes) <= slot_b);
                const bool use_la = can_la_reuse && (decode_slot < 0 || use_pingpong);
                const size_t base_off = use_pingpong ? (static_cast<size_t>(decode_slot & 1) * slot_b) : 0;
                const size_t lim_off = use_pingpong ? (base_off + slot_b) : stage_bytes;
                if (out_used_full_stage) *out_used_full_stage = (!use_pingpong);
                soff = base_off + (use_la ? la_soff : 0);

                const bool do_inline_patch = skip_d_tp_upload && (nr <= 32);
                if (!do_inline_patch) {
                    std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
                }
                last_ram_tp_patch.count = do_inline_patch ? nr : 0;
                for (int i = 0; i < nr; ++i) {
                    int e = active_ram[i];
                    const auto& em = ly.meta[e];
                    uint8_t* dst = nullptr;
                    if (use_la) {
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
                        if (soff + em.total_bytes > lim_off) {
                            throw std::runtime_error("Stage buffer overflow in decode stage_layer_experts");
                        }
                        dst = stage_buf + soff;
                        soff += em.total_bytes;
                        stat_h2d_bytes += em.total_bytes;
                    }
                    stage_ptrs[i] = dst;
                    const int64_t pg = reinterpret_cast<int64_t>(dst + em.off_g);
                    const int64_t pu = reinterpret_cast<int64_t>(dst + em.off_u);
                    const int64_t pd = reinterpret_cast<int64_t>(dst + em.off_d);
                    if (do_inline_patch) {
                        last_ram_tp_patch.e[i] = e;
                        last_ram_tp_patch.g[i] = pg;
                        last_ram_tp_patch.u[i] = pu;
                        last_ram_tp_patch.d[i] = pd;
                    } else {
                        ly.h_tp_stage_g[e] = pg;
                        ly.h_tp_stage_u[e] = pu;
                        ly.h_tp_stage_d[e] = pd;
                    }
                }
                if (!use_la) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
                    if (promo_done_ev0) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev0, 0));
                    if (!use_pingpong) {
                        if (down_done_ev_alt) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev_alt, 0));
                        if (promo_done_ev1) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev1, 0));
                    }
                }
                if (!do_inline_patch) {
                    INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));
                }

                // Pure 1CE sequential gu -> dn split on copy_stream:
                // Pass 1: Enqueue ALL pinned-RAM gu slices first (immediate 57.4 GB/s PCIe5 start!).
                // Pass 2: Parallel 8-thread bounce fill for any PageableRAM / Cold-NVMe experts overlapped with Pass 1!
                bool copied_full[kNumExperts] = {};
                BounceJob djobs[64];
                int n_djobs = 0;
                for (int i = 0; i < nr; ++i) {
                    if (from_la[i]) continue;
                    int e = active_ram[i];
                    const auto& em = ly.meta[e];
                    if (em.host_ptr && is_expert_host_pinned(ly, em)) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.off_d, cudaMemcpyHostToDevice, copy_stream));
                    } else if (em.host_ptr && !nvme_bounce_buf) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.off_d, cudaMemcpyHostToDevice, copy_stream));
                    } else if (n_djobs < 64) {
                        if (!nvme_bounce_buf || nvme_bounce_slots <= 0) {
                            throw std::runtime_error("Cold-NVMe expert routed in decode without nvme_bounce_buf");
                        }
                        if (!em.host_ptr && shard_fd[l] < 0) {
                            throw std::runtime_error("Cold-NVMe expert routed on layer " + std::to_string(l) + " with closed shard_fd");
                        }
                        const int s = nvme_slot_cursor;
                        nvme_slot_cursor = (nvme_slot_cursor + 1) % nvme_bounce_slots;
                        if (nvme_slot_in_flight[s]) {
                            INKD_CUDA_CHECK(cudaEventSynchronize(nvme_slot_ev[s]));
                            nvme_slot_in_flight[s] = false;
                        }
                        auto& j = djobs[n_djobs++];
                        j.em = &em;
                        j.mmap_base = em.host_ptr ? nullptr : shard_mmap[l];
                        j.dst_bounce = nvme_bounce_buf + static_cast<size_t>(s) * nvme_slot_stride;
                        j.dst_gpu = stage_ptrs[i];
                        j.bslot = s;
                        j.list_idx = i;
                        j.fd = shard_fd[l];
                        j.layer = l;
                        j.expert = e;
                        if (!em.host_ptr) {
                            stat_nvme_reads++;
                            stat_nvme_bytes += em.sz_g + em.sz_u + em.sz_d;
                        }
                        copied_full[i] = true;
                    } else {
                        int bslot = -1;
                        uint8_t* bbuf = em.host_ptr ? copy_pageable_expert_to_bounce(em, bslot) : read_nvme_expert_to_bounce(l, e, bslot);
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], bbuf, em.total_bytes, cudaMemcpyHostToDevice, copy_stream));
                        INKD_CUDA_CHECK(cudaEventRecord(nvme_slot_ev[bslot], copy_stream));
                        nvme_slot_in_flight[bslot] = true;
                        copied_full[i] = true;
                    }
                }
                if (n_djobs > 0) {
                    bounce_pool.dispatch(djobs, n_djobs);
                    bool enq[64] = {};
                    int rem = n_djobs, err_k = -1;
                    while (rem > 0) {
                        bool prog = false;
                        for (int k = 0; k < n_djobs; ++k) {
                            if (enq[k]) continue;
                            int st_j = djobs[k].state.load(std::memory_order_acquire);
                            if (st_j == 0) continue;
                            enq[k] = true; rem--; prog = true;
                            if (st_j == 2) { if (err_k < 0) err_k = k; continue; }
                            INKD_CUDA_CHECK(cudaMemcpyAsync(djobs[k].dst_gpu, djobs[k].dst_bounce, djobs[k].em->total_bytes, cudaMemcpyHostToDevice, copy_stream));
                            INKD_CUDA_CHECK(cudaEventRecord(nvme_slot_ev[djobs[k].bslot], copy_stream));
                            nvme_slot_in_flight[djobs[k].bslot] = true;
                        }
                        if (!prog && rem > 0) std::this_thread::yield();
                    }
                    bounce_pool.wait_all(n_djobs);
                    if (err_k >= 0) {
                        throw std::runtime_error("Cold-NVMe pread failed on layer " + std::to_string(djobs[err_k].layer) +
                                                 " expert " + std::to_string(djobs[err_k].expert));
                    }
                }
                if (use_la && la_used_ce2) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
                }
                INKD_CUDA_CHECK(cudaEventRecord(stage_gu_ready_ev, copy_stream));
                for (int i = 0; i < nr; ++i) {
                    if ((from_la[i] && !la_gu_only) || copied_full[i]) continue;
                    int e = active_ram[i];
                    const auto& em = ly.meta[e];
                    const size_t dn_b = em.total_bytes - em.off_d;
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        stage_ptrs[i] + em.off_d, em.host_ptr + em.off_d,
                        dn_b, cudaMemcpyHostToDevice, copy_stream));
                    if (from_la[i] && la_gu_only) stat_h2d_bytes += dn_b;
                }
                INKD_CUDA_CHECK(cudaEventRecord(ready_event, copy_stream));
            }
        } else if (have_la) {
            if (la_used_ce2 && la_copy_ev2) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            }
            if (la_used_ce1 && la_copy_ev && copy_stream2) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            }
        }
        // Reset lookahead state after consuming layer l
        la_layer = -1;
        la_slot = -1;
        la_count = 0;
        la_soff = 0;
        la_used_ce1 = false;
        la_used_ce2 = false;
        la_gu_only = false;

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

    // ds41d Ch. 83 (a439389): Zero-Sleep Mapped-Memory Spin Handoff + GPU Route-Plan Decode Staging!
    // Unifies Dual-CE Lookahead barriers, 2-wave prefill drain, shared SwapPool SLRU, and Cold-NVMe bounce!
    void stage_layer_experts_gpu_routed(
        int l,
        const int* d_pick,
        int P,
        uint64_t expected_seq,
        int gpu_route_mode,
        int moe_spin_us,
        cudaStream_t compute_stream,
        cudaStream_t copy_stream,
        cudaStream_t copy_stream2,
        cudaStream_t d2h_stream,
        cudaEvent_t pick_d2h_ev,
        cudaEvent_t down_done_ev,
        cudaEvent_t stage_gu_ready_ev,
        cudaEvent_t ready_event,
        cudaEvent_t d2h_evict_ev,
        cudaEvent_t* wave_ready_ev,
        cudaEvent_t* wave_aux_ev,
        bool enable_dyn_cache,
        int& out_n_vram,
        int& out_n_ram,
        int& out_n_vram_pairs,
        int& out_n_ram_pairs,
        int& out_max_bucket,
        PrefillWave* out_waves,
        int& out_n_waves,
        int decode_slot = -1,
        cudaEvent_t down_done_ev_alt = nullptr,
        cudaEvent_t promo_done_ev0 = nullptr,
        cudaEvent_t promo_done_ev1 = nullptr,
        bool* out_used_full_stage = nullptr,
        bool skip_d_tp_upload = false,
        bool skip_dyn_step_tick = false,
        int top_k = kTopK
    ) {
        (void)compute_stream;
        (void)d2h_stream;
        (void)d2h_evict_ev;
        auto& ly = layers[l];
        out_n_vram = 0;
        out_n_ram = 0;
        out_n_vram_pairs = 0;
        out_n_ram_pairs = 0;
        out_max_bucket = 1;
        out_n_waves = 0;
        n_pending_swaps = 0;
        last_ram_tp_patch.count = 0;
        if (out_used_full_stage) *out_used_full_stage = false;
        active_wave_layer = -1;
        active_n_waves = 0;
        active_enqueued = 0;
        if (P <= 0) return;
        if (P > 64) throw std::runtime_error("stage_layer_experts_gpu_routed requires P <= 64");

        // 1. Zero-sleep mapped-memory spin wait on GPU-written completion sequence (fallback to pick_d2h_ev)!
        spin_wait_route_pkt(expected_seq, pick_d2h_ev, moe_spin_us);

        // Snapshot compact route packet into local stack arrays immediately
        const int nv = h_route_pkt->nv;
        const int nr = h_route_pkt->nr;
        const int nv_pairs = h_route_pkt->nv_pairs;
        const int nr_pairs = h_route_pkt->nr_pairs;
        const int max_b = h_route_pkt->max_bucket;
        int active_vram[64], active_ram[64];
        int active_vram_cnt[64], active_ram_cnt[64];
        for (int i = 0; i < nv; ++i) {
            active_vram[i] = h_route_pkt->active_vram[i];
            active_vram_cnt[i] = h_route_pkt->active_vram_cnt[i];
        }
        for (int i = 0; i < nr; ++i) {
            active_ram[i] = h_route_pkt->active_ram[i];
            active_ram_cnt[i] = h_route_pkt->active_ram_cnt[i];
        }

        // Defensive drain if a stale 2-wave prefill prefetch exists
        if (pf_layer != -1) {
            if (pf_enqueued > 0) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_ready_ev[pf_enqueued - 1], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, wave_ready_ev[pf_enqueued - 1], 0));
            }
            pf_layer = -1;
            pf_n_waves = 0;
            pf_enqueued = 0;
        }

        // Optional --gpu-route check (mode 2): bit-exact verification against CPU reference on every field!
        if (gpu_route_mode == 2) {
            INKD_CUDA_CHECK(cudaEventSynchronize(pick_d2h_ev));
            int ref_pick[64] = {};
            INKD_CUDA_CHECK(cudaMemcpy(ref_pick, d_pick, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost));
            int ref_counts[kNumExperts] = {};
            int ref_av[64], ref_ar[64];
            int ref_nv = 0, ref_nr = 0;
            for (int p = 0; p < P; ++p) {
                int e = ref_pick[p];
                if (e < 0 || e >= kNumExperts) continue;
                if (ref_counts[e] == 0) {
                    if (ly.meta[e].in_vram) ref_av[ref_nv++] = e;
                    else ref_ar[ref_nr++] = e;
                }
                ref_counts[e]++;
            }
            int ref_off[kNumExperts];
            int cur_off = 0, ref_max_b = 1;
            int ref_items[3 * 64] = {};
            for (int i = 0; i < ref_nv; ++i) {
                int e = ref_av[i], c = ref_counts[e];
                ref_off[e] = cur_off;
                ref_items[3 * i + 0] = e;
                ref_items[3 * i + 1] = cur_off;
                ref_items[3 * i + 2] = c;
                if (c > ref_max_b) ref_max_b = c;
                cur_off += c;
            }
            const int ref_nv_pairs = cur_off;
            for (int i = 0; i < ref_nr; ++i) {
                int e = ref_ar[i], c = ref_counts[e];
                int idx = ref_nv + i;
                ref_off[e] = cur_off;
                ref_items[3 * idx + 0] = e;
                ref_items[3 * idx + 1] = cur_off;
                ref_items[3 * idx + 2] = c;
                if (c > ref_max_b) ref_max_b = c;
                cur_off += c;
            }
            const int ref_nr_pairs = cur_off - ref_nv_pairs;
            int ref_cursor[kNumExperts];
            for (int i = 0; i < ref_nv; ++i) ref_cursor[ref_av[i]] = ref_off[ref_av[i]];
            for (int i = 0; i < ref_nr; ++i) ref_cursor[ref_ar[i]] = ref_off[ref_ar[i]];
            int ref_members[64] = {};
            for (int p = 0; p < P; ++p) {
                int e = ref_pick[p];
                if (e >= 0 && e < kNumExperts) ref_members[ref_cursor[e]++] = p;
            }
            int gpu_counts[4] = {};
            int gpu_items[3 * 64] = {};
            int gpu_members[64] = {};
            INKD_CUDA_CHECK(cudaMemcpy(gpu_counts, d_counts, 4 * sizeof(int), cudaMemcpyDeviceToHost));
            if (nv + nr > 0) {
                INKD_CUDA_CHECK(cudaMemcpy(gpu_items, d_items, static_cast<size_t>(3 * (nv + nr)) * sizeof(int), cudaMemcpyDeviceToHost));
            }
            if (cur_off > 0) {
                INKD_CUDA_CHECK(cudaMemcpy(gpu_members, d_std_members, static_cast<size_t>(cur_off) * sizeof(int), cudaMemcpyDeviceToHost));
            }
            bool ok = (nv == ref_nv) && (nr == ref_nr) &&
                      (nv_pairs == ref_nv_pairs) && (nr_pairs == ref_nr_pairs) &&
                      (max_b == ref_max_b) &&
                      (gpu_counts[0] == ref_nv) && (gpu_counts[1] == ref_nr) && (gpu_counts[2] == ref_nv + ref_nr) &&
                      (ref_nr == 0 || gpu_counts[3] == ref_nr);
            for (int p = 0; ok && p < P; ++p) ok = ok && (h_route_pkt->pick[p] == ref_pick[p]);
            for (int i = 0; ok && i < ref_nv; ++i) ok = ok && (active_vram[i] == ref_av[i]) && (active_vram_cnt[i] == ref_counts[ref_av[i]]);
            for (int i = 0; ok && i < ref_nr; ++i) ok = ok && (active_ram[i] == ref_ar[i]) && (active_ram_cnt[i] == ref_counts[ref_ar[i]]);
            for (int i = 0; ok && i < 3 * (ref_nv + ref_nr); ++i) ok = ok && (gpu_items[i] == ref_items[i]);
            for (int i = 0; ok && i < cur_off; ++i) ok = ok && (gpu_members[i] == ref_members[i]);
            if (!ok) {
                stat_gpu_route_mismatches++;
                fprintf(stderr, "[inkd-gpu-route] MISMATCH at layer %d (P=%d): gpu=(nv=%d,nr=%d,vp=%d,rp=%d,mb=%d) ref=(nv=%d,nr=%d,vp=%d,rp=%d,mb=%d)\n",
                        l, P, nv, nr, nv_pairs, nr_pairs, max_b, ref_nv, ref_nr, ref_nv_pairs, ref_nr_pairs, ref_max_b);
            }
        }
        stat_gpu_route_layers++;

        // 2. Exact hit stats + SLRU EMA hotness score updates (100% bit-exact vs CPU path!)
        for (int i = 0; i < nv; ++i) {
            ly.meta[active_vram[i]].hits++;
            ly.meta[active_vram[i]].token_hits += static_cast<uint64_t>(active_vram_cnt[i]);
        }
        for (int i = 0; i < nr; ++i) {
            ly.meta[active_ram[i]].hits++;
            ly.meta[active_ram[i]].token_hits += static_cast<uint64_t>(active_ram_cnt[i]);
        }
        stat_vram_hits += static_cast<uint64_t>(nv);
        stat_ram_misses += static_cast<uint64_t>(nr);

        const bool do_dyn = enable_dyn_cache && (P <= 64) && (nr > 0) && ly.host_is_pinned && (ly.swap_pool_idx >= 0);
        if (enable_dyn_cache && P <= 64 && ly.host_is_pinned) {
            if (!skip_dyn_step_tick) ly.dyn_step++;
            const uint64_t step = ly.dyn_step;
            for (int i = 0; i < nv; ++i) {
                auto& em = ly.meta[active_vram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += 1.0f + 0.25f * static_cast<float>(active_vram_cnt[i] - 1);
                em.last_step = step;
            }
            for (int i = 0; i < nr; ++i) {
                auto& em = ly.meta[active_ram[i]];
                if (em.score > 0.0f && step > em.last_step) {
                    em.score *= decay99(step - em.last_step);
                }
                em.score += 1.0f + 0.25f * static_cast<float>(active_ram_cnt[i] - 1);
                em.last_step = step;
            }
        }

        vram_wave = PrefillWave{0, nv, 0, 0, 0, 0, 0, 0};
        out_n_waves = (nr > 0) ? 1 : 0;
        if (nr > 0) {
            out_waves[0] = PrefillWave{nv, nr, 0, 0, 0, 0, 0, 0};
        }
        out_n_vram = nv;
        out_n_ram = nr;
        out_n_vram_pairs = nv_pairs;
        out_n_ram_pairs = nr_pairs;
        out_max_bucket = max_b;

        // 3. NO d_meta_slab H2D upload needed — GPU already wrote d_counts/d_items/d_std_members in L2/VRAM!
        uint8_t* stage_ptrs[64] = {};
        bool from_la[64] = {};
        const bool have_la = (la_layer == l) && (la_count > 0);
        // Defensive cross-stream drain if stale lookahead copies exist from another layer
        if (!have_la && (la_used_ce1 || la_used_ce2)) {
            if (la_used_ce2 && la_copy_ev2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            if (la_used_ce1 && la_copy_ev && copy_stream2) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            la_layer = -1;
            la_slot = -1;
            la_count = 0;
            la_soff = 0;
            la_used_ce1 = false;
            la_used_ce2 = false;
        }
        if (nr > 0) {
            const size_t slot_b = eff_wave_slot_bytes();
            const bool can_la_reuse = have_la && (decode_slot < 0 || la_slot == decode_slot);
            size_t miss_bytes = 0;
            for (int i = 0; i < nr; ++i) {
                int e = active_ram[i];
                bool hit_la = false;
                if (can_la_reuse) {
                    for (int j = 0; j < la_count; ++j) if (la_ids[j] == e) { hit_la = true; break; }
                }
                if (!hit_la) miss_bytes += ly.meta[e].total_bytes;
            }
            const bool use_pingpong = (decode_slot >= 0) && (((can_la_reuse ? la_soff : 0) + miss_bytes) <= slot_b);
            const bool use_la = can_la_reuse && (decode_slot < 0 || use_pingpong);
            const size_t base_off = use_pingpong ? (static_cast<size_t>(decode_slot & 1) * slot_b) : 0;
            const size_t lim_off = use_pingpong ? (base_off + slot_b) : stage_bytes;
            if (out_used_full_stage) *out_used_full_stage = (!use_pingpong);
            size_t soff = base_off + (use_la ? la_soff : 0);

            const bool do_inline_patch = skip_d_tp_upload && (nr <= 32);
            if (!do_inline_patch) {
                std::memcpy(ly.h_tp_stage_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t));
            }
            last_ram_tp_patch.count = do_inline_patch ? nr : 0;
            for (int i = 0; i < nr; ++i) {
                int e = active_ram[i];
                const auto& em = ly.meta[e];
                uint8_t* dst = nullptr;
                if (use_la) {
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
                    if (soff + em.total_bytes > lim_off) {
                        throw std::runtime_error("Stage buffer overflow in stage_layer_experts_gpu_routed");
                    }
                    dst = stage_buf + soff;
                    soff += em.total_bytes;
                    stat_h2d_bytes += em.total_bytes;
                }
                stage_ptrs[i] = dst;
                const int64_t pg = reinterpret_cast<int64_t>(dst + em.off_g);
                const int64_t pu = reinterpret_cast<int64_t>(dst + em.off_u);
                const int64_t pd = reinterpret_cast<int64_t>(dst + em.off_d);
                if (do_inline_patch) {
                    last_ram_tp_patch.e[i] = e;
                    last_ram_tp_patch.g[i] = pg;
                    last_ram_tp_patch.u[i] = pu;
                    last_ram_tp_patch.d[i] = pd;
                } else {
                    ly.h_tp_stage_g[e] = pg;
                    ly.h_tp_stage_u[e] = pu;
                    ly.h_tp_stage_d[e] = pd;
                }
            }
            if (!use_la) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
                if (promo_done_ev0) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev0, 0));
                if (!use_pingpong) {
                    if (down_done_ev_alt) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev_alt, 0));
                    if (promo_done_ev1) INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev1, 0));
                }
            }
            if (!do_inline_patch) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_g, ly.h_tp_stage_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, copy_stream));
            }

            // Pure 1CE sequential gu -> dn split on copy_stream via batched cudaMemcpyBatchAsync!
            bool copied_full[64] = {};
            BounceJob djobs[64];
            int n_djobs = 0;
            void *gu_dst[64], *gu_src[64];
            size_t gu_sz[64];
            size_t n_gu = 0;
            for (int i = 0; i < nr; ++i) {
                if (from_la[i]) continue;
                int e = active_ram[i];
                const auto& em = ly.meta[e];
                if (em.host_ptr && is_expert_host_pinned(ly, em)) {
                    gu_dst[n_gu] = stage_ptrs[i]; gu_src[n_gu] = em.host_ptr; gu_sz[n_gu] = em.off_d; n_gu++;
                } else if (em.host_ptr && !nvme_bounce_buf) {
                    INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i], em.host_ptr, em.off_d, cudaMemcpyHostToDevice, copy_stream));
                } else {
                    if (!nvme_bounce_buf || nvme_bounce_slots <= 0) {
                        throw std::runtime_error("Cold-NVMe expert routed in decode without nvme_bounce_buf");
                    }
                    if (!em.host_ptr && shard_fd[l] < 0) {
                        throw std::runtime_error("Cold-NVMe expert routed on layer " + std::to_string(l) + " with closed shard_fd");
                    }
                    const int s = nvme_slot_cursor;
                    nvme_slot_cursor = (nvme_slot_cursor + 1) % nvme_bounce_slots;
                    if (nvme_slot_in_flight[s]) {
                        INKD_CUDA_CHECK(cudaEventSynchronize(nvme_slot_ev[s]));
                        nvme_slot_in_flight[s] = false;
                    }
                    auto& j = djobs[n_djobs++];
                    j.em = &em;
                    j.mmap_base = em.host_ptr ? nullptr : shard_mmap[l];
                    j.dst_bounce = nvme_bounce_buf + static_cast<size_t>(s) * nvme_slot_stride;
                    j.dst_gpu = stage_ptrs[i];
                    j.bslot = s;
                    j.list_idx = i;
                    j.fd = shard_fd[l];
                    j.layer = l;
                    j.expert = e;
                    if (!em.host_ptr) {
                        stat_nvme_reads++;
                        stat_nvme_bytes += em.sz_g + em.sz_u + em.sz_d;
                    }
                    copied_full[i] = true;
                }
            }
            enqueue_h2d_batch(gu_dst, gu_src, gu_sz, n_gu, copy_stream);
            if (n_djobs > 0) {
                bounce_pool.dispatch(djobs, n_djobs);
                bool enq[64] = {};
                int rem = n_djobs, err_k = -1;
                while (rem > 0) {
                    bool prog = false;
                    for (int k = 0; k < n_djobs; ++k) {
                        if (enq[k]) continue;
                        int st_j = djobs[k].state.load(std::memory_order_acquire);
                        if (st_j == 0) continue;
                        enq[k] = true; rem--; prog = true;
                        if (st_j == 2) { if (err_k < 0) err_k = k; continue; }
                        INKD_CUDA_CHECK(cudaMemcpyAsync(djobs[k].dst_gpu, djobs[k].dst_bounce, djobs[k].em->total_bytes, cudaMemcpyHostToDevice, copy_stream));
                        INKD_CUDA_CHECK(cudaEventRecord(nvme_slot_ev[djobs[k].bslot], copy_stream));
                        nvme_slot_in_flight[djobs[k].bslot] = true;
                    }
                    if (!prog && rem > 0) std::this_thread::yield();
                }
                bounce_pool.wait_all(n_djobs);
                if (err_k >= 0) {
                    throw std::runtime_error("Cold-NVMe pread failed on layer " + std::to_string(djobs[err_k].layer) +
                                             " expert " + std::to_string(djobs[err_k].expert));
                }
            }
            if (use_la && la_used_ce2) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            }
            INKD_CUDA_CHECK(cudaEventRecord(stage_gu_ready_ev, copy_stream));
            {
                void *dn_dst[64], *dn_src[64];
                size_t dn_sz[64];
                size_t n_dn = 0;
                for (int i = 0; i < nr; ++i) {
                    if ((from_la[i] && !la_gu_only) || copied_full[i]) continue;
                    int e = active_ram[i];
                    const auto& em = ly.meta[e];
                    const size_t dn_b = em.total_bytes - em.off_d;
                    if (is_expert_host_pinned(ly, em)) {
                        dn_dst[n_dn] = stage_ptrs[i] + em.off_d; dn_src[n_dn] = em.host_ptr + em.off_d; dn_sz[n_dn] = dn_b; n_dn++;
                    } else {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(stage_ptrs[i] + em.off_d, em.host_ptr + em.off_d, dn_b, cudaMemcpyHostToDevice, copy_stream));
                    }
                    if (from_la[i] && la_gu_only) stat_h2d_bytes += dn_b;
                }
                enqueue_h2d_batch(dn_dst, dn_src, dn_sz, n_dn, copy_stream);
            }
            INKD_CUDA_CHECK(cudaEventRecord(ready_event, copy_stream));
        } else if (have_la) {
            if (la_used_ce2 && la_copy_ev2) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, la_copy_ev2, 0));
            }
            if (la_used_ce1 && la_copy_ev && copy_stream2) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, la_copy_ev, 0));
            }
        }
        la_layer = -1;
        la_slot = -1;
        la_count = 0;
        la_soff = 0;
        la_used_ce1 = false;
        la_used_ce2 = false;
        la_gu_only = false;

        evict_armed = do_dyn;
        if (do_dyn) {
            evict_layer = l;
            evict_nr = nr;
            std::memcpy(evict_active_ram, active_ram, static_cast<size_t>(nr) * sizeof(int));
            std::memcpy(evict_stage_ptrs, stage_ptrs, static_cast<size_t>(nr) * sizeof(uint8_t*));
            std::memset(evict_counts, 0, sizeof(evict_counts));
            for (int i = 0; i < nv; ++i) evict_counts[active_vram[i]] = active_vram_cnt[i];
            for (int i = 0; i < nr; ++i) evict_counts[active_ram[i]] = active_ram_cnt[i];
        }
    }

    // 5. Deferred PCIe5 D2H eviction using shared per-size-class SwapPools (gated on wait_h2d_ev so D2H NEVER slows H2D!)
    void start_layer_evictions(int l, cudaStream_t d2h_stream, cudaEvent_t d2h_evict_ev, cudaEvent_t wait_h2d_ev = nullptr) {
        if (!evict_armed || evict_layer != l) return;
        evict_armed = false;
        auto& ly = layers[l];
        if (ly.swap_pool_idx < 0 || swap_pools.empty()) return;
        const int nr = evict_nr;
        const uint64_t step = ly.dyn_step;
        bool victim_used[kNumExperts] = {};
        std::vector<int> pool_slot_cursor(swap_pools.size(), 0);
        int order[kNumExperts];
        for (int i = 0; i < nr; ++i) order[i] = i;
        std::sort(order, order + nr, [&](int a, int b) {
            return ly.meta[evict_active_ram[a]].score > ly.meta[evict_active_ram[b]].score;
        });
        const int swap_cap = (nr >= 5) ? kMaxSwapsPerLayer : 4;
        for (int k = 0; k < nr && n_pending_swaps < swap_cap; ++k) {
            int idx_r = order[k];
            int e_in = evict_active_ram[idx_r];
            // Never swap a Cold-NVMe, pageable, or temp-evict expert into a permanent pinned SwapPool slot!
            if (!is_expert_host_pinned(ly, ly.meta[e_in]) || ly.meta[e_in].host_from_evict) continue;
            const auto& em_in = ly.meta[e_in];
            const int pidx = find_swap_pool(em_in.total_bytes);
            if (pidx < 0 || pool_slot_cursor[static_cast<size_t>(pidx)] >= kMaxSwapsPerLayer) continue;
            const float sc_in = em_in.score;
            int best_v = -1;
            float best_sc = 1e30f;
            for (int e = 0; e < kNumExperts; ++e) {
                const auto& em = ly.meta[e];
                if (!em.in_vram || em.total_bytes != em_in.total_bytes || evict_counts[e] > 0 || victim_used[e]) continue;
                float eff = (em.score > 0.0f && step > em.last_step)
                                ? em.score * decay99(step - em.last_step)
                                : em.score;
                if (eff < best_sc) {
                    best_sc = eff;
                    best_v = e;
                    if (eff == 0.0f) break;
                }
            }
            if (best_v < 0) continue;
            // Require genuine sustained hotness hysteresis (prevents 98% thrashing swaps on B=4..8 bursts!)
            bool admit = (sc_in >= 2.5f && best_sc < 0.50f * sc_in);
            if (!admit) continue;

            if (n_pending_swaps == 0) {
                if (wait_h2d_ev) {
                    // Gate D2H eviction AFTER critical-path H2D completes -> eliminates +50% PCIe full-duplex slowdown!
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, wait_h2d_ev, 0));
                }
                if (swap_recycle_armed && swap_recycle_ev) {
                    // Ensure any recycled old_host_in slot from a previous layer finished H2D before D2H writes it!
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, swap_recycle_ev, 0));
                }
            }
            victim_used[best_v] = true;
            const int pslot = pool_slot_cursor[static_cast<size_t>(pidx)]++;
            const int slot_i = n_pending_swaps++;
            uint8_t* dst_ram = swap_pools[static_cast<size_t>(pidx)].slots[pslot];
            const auto& em_out = ly.meta[best_v];
            INKD_CUDA_CHECK(cudaMemcpyAsync(dst_ram, em_out.vram_ptr, em_out.total_bytes, cudaMemcpyDeviceToHost, d2h_stream));
            pending_swaps[slot_i] = {e_in, best_v, evict_stage_ptrs[idx_r], em_out.vram_ptr, em_in.host_ptr, dst_ram, em_in.total_bytes, pidx, pslot};
        }
        if (n_pending_swaps > 0) {
            INKD_CUDA_CHECK(cudaEventRecord(d2h_evict_ev, d2h_stream));
        }
    }

    // Async zero-stall promotion on d2h_stream: waits for down_done_ev_slot, runs D2D + 1-warp inline table patch,
    // updates chunked VRAM slab metadata identically to finish_layer_promotions, and records promo_done_ev_slot!
    void finish_layer_promotions_async(
        int l, cudaStream_t d2h_stream, cudaEvent_t down_done_ev_slot, cudaEvent_t promo_done_ev_slot
    ) {
        if (n_pending_swaps <= 0) return;
        auto& ly = layers[l];
        INKD_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, down_done_ev_slot, 0));
        VramSwapPatch patch{};
        patch.count = n_pending_swaps;
        for (int i = 0; i < n_pending_swaps; ++i) {
            const auto& sw = pending_swaps[i];
            INKD_CUDA_CHECK(cudaMemcpyAsync(sw.vram_dst, sw.stage_src, sw.nbytes, cudaMemcpyDeviceToDevice, d2h_stream));
            auto& em_in = ly.meta[sw.e_in];
            auto& em_out = ly.meta[sw.e_out];
            const int dst_chunk = em_out.vram_chunk;
            const int dst_slot = em_out.vram_slot;
            em_in.in_vram = true;
            em_in.in_ram = false;
            em_in.vram_ptr = sw.vram_dst;
            em_in.host_ptr = nullptr;
            em_in.host_pinned = false;
            em_in.host_from_evict = false;
            em_in.host_evict_slab_idx = -1;
            em_in.vram_chunk = dst_chunk;
            em_in.vram_slot = dst_slot;
            if (dst_chunk >= 0 && static_cast<size_t>(dst_chunk) < vram_chunks.size() &&
                dst_slot >= 0 && dst_slot < vram_chunks[static_cast<size_t>(dst_chunk)].slot_count) {
                vram_chunks[static_cast<size_t>(dst_chunk)].slot_expert[static_cast<size_t>(dst_slot)] = sw.e_in;
            }
            em_out.in_vram = false;
            em_out.in_ram = true;
            em_out.vram_ptr = nullptr;
            em_out.vram_chunk = -1;
            em_out.vram_slot = -1;
            em_out.host_ptr = sw.new_host_out;
            em_out.host_pinned = true;
            em_out.host_from_evict = false;
            em_out.host_evict_slab_idx = -1;
            swap_pools[static_cast<size_t>(sw.pool_idx)].slots[sw.pool_slot] = sw.old_host_in;

            const int64_t pg = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_g);
            const int64_t pu = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_u);
            const int64_t pd = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_d);
            ly.h_tp_vram_g[sw.e_in] = pg;
            ly.h_tp_vram_u[sw.e_in] = pu;
            ly.h_tp_vram_d[sw.e_in] = pd;
            ly.h_tp_vram_g[sw.e_out] = 0;
            ly.h_tp_vram_u[sw.e_out] = 0;
            ly.h_tp_vram_d[sw.e_out] = 0;
            if (ly.h_in_vram) {
                ly.h_in_vram[sw.e_in] = 1u;
                ly.h_in_vram[sw.e_out] = 0u;
            }
            patch.e_in[i] = sw.e_in;
            patch.e_out[i] = sw.e_out;
            patch.g[i] = pg;
            patch.u[i] = pu;
            patch.d[i] = pd;
            stat_swaps++;
        }
        refresh_layer_vram_k2_mask(l);
        launch_ink_patch_vram_swaps(ly.d_tp_vram_g, ly.d_tp_vram_u, ly.d_tp_vram_d, ly.d_in_vram, patch, d2h_stream);
        if (promo_done_ev_slot) {
            INKD_CUDA_CHECK(cudaEventRecord(promo_done_ev_slot, d2h_stream));
        }
        ensure_swap_event();
        INKD_CUDA_CHECK(cudaEventRecord(swap_recycle_ev, d2h_stream));
        swap_recycle_armed = true;
        n_pending_swaps = 0;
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
            const int dst_chunk = em_out.vram_chunk;
            const int dst_slot = em_out.vram_slot;
            em_in.in_vram = true;
            em_in.in_ram = false;
            em_in.vram_ptr = sw.vram_dst;
            em_in.host_ptr = nullptr;
            em_in.host_pinned = false;
            em_in.host_from_evict = false;
            em_in.host_evict_slab_idx = -1;
            em_in.vram_chunk = dst_chunk;
            em_in.vram_slot = dst_slot;
            if (dst_chunk >= 0 && static_cast<size_t>(dst_chunk) < vram_chunks.size() &&
                dst_slot >= 0 && dst_slot < vram_chunks[static_cast<size_t>(dst_chunk)].slot_count) {
                vram_chunks[static_cast<size_t>(dst_chunk)].slot_expert[static_cast<size_t>(dst_slot)] = sw.e_in;
            }
            em_out.in_vram = false;
            em_out.in_ram = true;
            em_out.vram_ptr = nullptr;
            em_out.vram_chunk = -1;
            em_out.vram_slot = -1;
            em_out.host_ptr = sw.new_host_out;
            em_out.host_pinned = true;
            em_out.host_from_evict = false;
            em_out.host_evict_slab_idx = -1;
            swap_pools[static_cast<size_t>(sw.pool_idx)].slots[sw.pool_slot] = sw.old_host_in;

            ly.h_tp_vram_g[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_g);
            ly.h_tp_vram_u[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_u);
            ly.h_tp_vram_d[sw.e_in] = reinterpret_cast<int64_t>(sw.vram_dst + em_in.off_d);
            ly.h_tp_vram_g[sw.e_out] = 0;
            ly.h_tp_vram_u[sw.e_out] = 0;
            ly.h_tp_vram_d[sw.e_out] = 0;
            if (ly.h_in_vram) {
                ly.h_in_vram[sw.e_in] = 1u;
                ly.h_in_vram[sw.e_out] = 0u;
            }
            stat_swaps++;
        }
        // 1 contiguous 9KB DMA for permanent VRAM pointer table + 384B residency bitmap update
        INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_tp_vram_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice, compute_stream));
        if (ly.d_in_vram && ly.h_in_vram) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(ly.d_in_vram, ly.h_in_vram, kNumExperts * sizeof(uint8_t), cudaMemcpyHostToDevice, compute_stream));
        }
        ensure_swap_event();
        INKD_CUDA_CHECK(cudaEventRecord(swap_recycle_ev, compute_stream));
        swap_recycle_armed = true;
        n_pending_swaps = 0;
    }

    bool ensure_shard_open(int l) {
        if (l < 0 || l >= kNumLayers) return false;
        if (shard_fd[l] >= 0) return true;
        if (shard_paths[l].empty()) return false;
        int fd = ::open(shard_paths[l].c_str(), O_RDONLY);
        if (fd < 0) return false;
        shard_fd[l] = fd;
        return true;
    }

    void read_nvme_expert_into_buf(int l, int e, uint8_t* dst) {
        if (!ensure_shard_open(l)) {
            throw std::runtime_error("Cold-NVMe expert shard unavailable for layer " + std::to_string(l));
        }
        const int fd = shard_fd[l];
        const auto& em = layers[l].meta[e];
        auto pread_exact = [&](size_t foff, void* out, size_t nb) {
            uint8_t* p = static_cast<uint8_t*>(out);
            size_t rem = nb;
            while (rem > 0) {
                ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(foff));
                if (r <= 0) {
                    throw std::runtime_error("Cold-NVMe pread failed on layer " + std::to_string(l) +
                                             " expert " + std::to_string(e));
                }
                p += r;
                foff += static_cast<size_t>(r);
                rem -= static_cast<size_t>(r);
            }
        };
        pread_exact(em.file_off_g, dst + em.off_g, em.sz_g);
        pread_exact(em.file_off_u, dst + em.off_u, em.sz_u);
        pread_exact(em.file_off_d, dst + em.off_d, em.sz_d);
        stat_nvme_reads++;
        stat_nvme_bytes += em.sz_g + em.sz_u + em.sz_d;
    }

    void reset_inflight_staging_state() {
        pf_layer = -1;
        pf_n_waves = 0;
        pf_enqueued = 0;
        active_wave_layer = -1;
        active_n_waves = 0;
        active_enqueued = 0;
        la_layer = -1;
        la_slot = -1;
        la_count = 0;
        la_soff = 0;
        la_used_ce1 = false;
        la_used_ce2 = false;
        last_ram_tp_patch.count = 0;
        evict_armed = false;
        evict_layer = -1;
        evict_nr = 0;
        n_pending_swaps = 0;
        swap_recycle_armed = false;
        for (int s = 0; s < kNvmeBounceSlots; ++s) nvme_slot_in_flight[s] = false;
    }

    void release_zero_ref_evict_slabs() {
        bool freed_pageable = false;
        for (auto& es : evict_host_slabs) {
            if (es.ptr != nullptr && es.ref_count <= 0) {
                if (es.is_pinned) {
                    cudaFreeHost(es.ptr);
                    pinned_used_bytes = (pinned_used_bytes >= es.alloc_bytes) ? (pinned_used_bytes - es.alloc_bytes) : 0ull;
                } else {
                    std::free(es.ptr);
                    freed_pageable = true;
                }
                es.ptr = nullptr;
                es.alloc_bytes = 0;
                es.is_pinned = false;
                es.ref_count = 0;
            }
        }
#ifdef __linux__
        if (freed_pageable) malloc_trim(0);
#endif
    }

    void sync_layer_device_tables(int l) {
        auto& ly = layers[l];
        if (ly.d_tp_vram_g && ly.h_tp_vram_g) {
            INKD_CUDA_CHECK(cudaMemcpy(ly.d_tp_vram_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice));
        }
        if (ly.d_tp_g && ly.h_tp_vram_g) {
            INKD_CUDA_CHECK(cudaMemcpy(ly.d_tp_g, ly.h_tp_vram_g, 3 * kNumExperts * sizeof(int64_t), cudaMemcpyHostToDevice));
        }
        if (ly.d_in_vram && ly.h_in_vram) {
            INKD_CUDA_CHECK(cudaMemcpy(ly.d_in_vram, ly.h_in_vram, kNumExperts * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
    }

    // Dynamic VRAM lending: evict coldest VRAM expert chunks (~256 MiB each) to Pinned/Pageable RAM or Cold-NVMe
    // and cudaFree() those chunks so dynamic KV ring growth immediately receives real GPU VRAM!
    // 100% lossless (0 bit diffs): EXL3 weights are read-only static tensors; every evicted expert remains
    // reachable via Host RAM (D2H migrated) or Cold-NVMe shard pread().
    size_t evict_vram_bytes(size_t bytes_needed) {
        if (bytes_needed == 0 || vram_chunks.empty()) return 0;
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
        reset_inflight_staging_state();

        struct ChunkCand {
            int ci;
            double mean_score;
            uint64_t sum_hits;
            int layer_chunk_idx;
            int layer_idx;
        };
        std::vector<ChunkCand> cands;
        cands.reserve(vram_chunks.size());
        for (size_t ci = 0; ci < vram_chunks.size(); ++ci) {
            const auto& ch = vram_chunks[ci];
            if (!ch.allocated || !ch.ptr || ch.layer_idx < 0 || ch.layer_idx >= kNumLayers) continue;
            const auto& ly = layers[ch.layer_idx];
            const uint64_t step = ly.dyn_step;
            double sum_sc = 0.0;
            uint64_t sum_h = 0;
            int live = 0;
            for (int s = 0; s < ch.slot_count; ++s) {
                const int e = ch.slot_expert[static_cast<size_t>(s)];
                if (e < 0 || e >= kNumExperts) continue;
                const auto& em = ly.meta[e];
                const float eff = (em.score > 0.0f && step > em.last_step)
                                      ? em.score * decay99(step - em.last_step)
                                      : em.score;
                sum_sc += static_cast<double>(eff);
                sum_h += em.hits;
                live++;
            }
            const double mean_sc = (live > 0) ? (sum_sc / static_cast<double>(live)) : 0.0;
            cands.push_back({static_cast<int>(ci), mean_sc, sum_h, ch.layer_chunk_idx, ch.layer_idx});
        }
        std::sort(cands.begin(), cands.end(), [&](const ChunkCand& a, const ChunkCand& b) {
            if (loop_b5_pin_enabled) {
                const bool ab5 = (a.layer_idx >= 30 && a.layer_idx <= 35);
                const bool bb5 = (b.layer_idx >= 30 && b.layer_idx <= 35);
                if (ab5 != bb5) return !ab5;  // Evict non-B5 chunks strictly before B5 (L30..35)!
            }
            if (std::fabs(a.mean_score - b.mean_score) > 1e-6) return a.mean_score < b.mean_score;
            if (a.sum_hits != b.sum_hits) return a.sum_hits < b.sum_hits;
            if (a.layer_chunk_idx != b.layer_chunk_idx) return a.layer_chunk_idx > b.layer_chunk_idx;
            return a.layer_idx > b.layer_idx;
        });

        bool layer_dirty[kNumLayers] = {};
        size_t bytes_freed = 0;
        size_t chunks_freed = 0;
        for (const auto& cand : cands) {
            if (bytes_freed >= bytes_needed) break;
            auto& ch = vram_chunks[static_cast<size_t>(cand.ci)];
            const int l = ch.layer_idx;
            auto& ly = layers[l];

            int live_cnt = 0;
            size_t live_bytes = 0;
            for (int s = 0; s < ch.slot_count; ++s) {
                const int e = ch.slot_expert[static_cast<size_t>(s)];
                if (e >= 0 && e < kNumExperts && ly.meta[e].in_vram) {
                    live_cnt++;
                    live_bytes += ly.meta[e].total_bytes;
                }
            }

            const bool has_shard = (shard_fd[l] >= 0) || !shard_paths[l].empty();
            const bool can_use_ram = (!ram_cap_enabled) || (total_ram_bytes + live_bytes <= ram_cap_bytes) || !has_shard;

            if (live_cnt > 0) {
                if (can_use_ram) {
                    size_t match_perm_cnt = 0;
                    for (const auto& hs : ly.free_perm_host_slots) {
                        if (hs.nbytes == ch.slot_bytes) match_perm_cnt++;
                    }
                    if (match_perm_cnt >= static_cast<size_t>(live_cnt)) {
                        // Reuse permanent layer host slots of exact matching size class freed during a prior reclaim (0 new host allocation!)
                        for (int s = 0; s < ch.slot_count; ++s) {
                            const int e = ch.slot_expert[static_cast<size_t>(s)];
                            if (e < 0 || e >= kNumExperts || !ly.meta[e].in_vram) continue;
                            auto& em = ly.meta[e];
                            FreePermHostSlot hs{};
                            for (size_t fi = ly.free_perm_host_slots.size(); fi > 0; --fi) {
                                if (ly.free_perm_host_slots[fi - 1].nbytes == em.total_bytes) {
                                    hs = ly.free_perm_host_slots[fi - 1];
                                    ly.free_perm_host_slots[fi - 1] = ly.free_perm_host_slots.back();
                                    ly.free_perm_host_slots.pop_back();
                                    break;
                                }
                            }
                            INKD_CUDA_CHECK(cudaMemcpy(hs.ptr, em.vram_ptr, em.total_bytes, cudaMemcpyDeviceToHost));
                            em.in_vram = false;
                            em.in_ram = true;
                            em.vram_ptr = nullptr;
                            em.vram_chunk = -1;
                            em.vram_slot = -1;
                            em.host_ptr = hs.ptr;
                            em.host_pinned = hs.is_pinned;
                            em.host_from_evict = false;
                            em.host_evict_slab_idx = -1;
                            total_vram_experts = (total_vram_experts > 0) ? (total_vram_experts - 1) : 0;
                            total_vram_bytes = (total_vram_bytes >= em.total_bytes) ? (total_vram_bytes - em.total_bytes) : 0;
                            total_ram_experts++;
                            total_ram_bytes += em.total_bytes;
                            if (hs.is_pinned) {
                                total_pinned_ram_experts++;
                                total_pinned_ram_bytes += em.total_bytes;
                            } else {
                                total_pageable_ram_experts++;
                                total_pageable_ram_bytes += em.total_bytes;
                            }
                            if (ly.h_tp_vram_g) {
                                ly.h_tp_vram_g[e] = 0;
                                ly.h_tp_vram_u[e] = 0;
                                ly.h_tp_vram_d[e] = 0;
                            }
                            if (ly.h_in_vram) ly.h_in_vram[e] = 0u;
                            ch.slot_expert[static_cast<size_t>(s)] = -1;
                        }
                    } else {
                        // Allocate one contiguous EvictedHostSlab (pinned if within pinned_budget, else pageable) & D2H copy in 1 DMA!
                        uint8_t* slab_ptr = nullptr;
                        bool is_pinned = false;
                        if (pinned_budget_bytes > 0 && pinned_used_bytes + ch.alloc_bytes <= pinned_budget_bytes) {
                            if (cudaHostAlloc(&slab_ptr, ch.alloc_bytes, cudaHostAllocDefault) == cudaSuccess) {
                                is_pinned = true;
                                pinned_used_bytes += ch.alloc_bytes;
                            } else {
                                (void)cudaGetLastError();
                                slab_ptr = nullptr;
                            }
                        }
                        if (!slab_ptr) {
                            const size_t aligned_sz = (ch.alloc_bytes + 4095ull) & ~4095ull;
                            slab_ptr = static_cast<uint8_t*>(std::aligned_alloc(4096, aligned_sz));
                            if (!slab_ptr) {
                                if (!has_shard) {
                                    throw std::runtime_error("aligned_alloc failed in evict_vram_bytes (no disk shard fallback)");
                                }
                            }
                        }
                        if (slab_ptr) {
                            INKD_CUDA_CHECK(cudaMemcpy(slab_ptr, ch.ptr, ch.alloc_bytes, cudaMemcpyDeviceToHost));
                            int slab_idx = -1;
                            for (size_t si = 0; si < evict_host_slabs.size(); ++si) {
                                if (evict_host_slabs[si].ptr == nullptr) {
                                    slab_idx = static_cast<int>(si);
                                    break;
                                }
                            }
                            if (slab_idx < 0) {
                                slab_idx = static_cast<int>(evict_host_slabs.size());
                                evict_host_slabs.push_back(EvictedHostSlab{});
                            }
                            auto& es = evict_host_slabs[static_cast<size_t>(slab_idx)];
                            es.ptr = slab_ptr;
                            es.alloc_bytes = ch.alloc_bytes;
                            es.is_pinned = is_pinned;
                            es.ref_count = 0;
                            for (int s = 0; s < ch.slot_count; ++s) {
                                const int e = ch.slot_expert[static_cast<size_t>(s)];
                                if (e < 0 || e >= kNumExperts || !ly.meta[e].in_vram) continue;
                                auto& em = ly.meta[e];
                                em.in_vram = false;
                                em.in_ram = true;
                                em.vram_ptr = nullptr;
                                em.vram_chunk = -1;
                                em.vram_slot = -1;
                                em.host_ptr = slab_ptr + static_cast<size_t>(s) * ch.slot_bytes;
                                em.host_pinned = is_pinned;
                                em.host_from_evict = true;
                                em.host_evict_slab_idx = slab_idx;
                                es.ref_count++;
                                total_vram_experts = (total_vram_experts > 0) ? (total_vram_experts - 1) : 0;
                                total_vram_bytes = (total_vram_bytes >= em.total_bytes) ? (total_vram_bytes - em.total_bytes) : 0;
                                total_ram_experts++;
                                total_ram_bytes += em.total_bytes;
                                if (is_pinned) {
                                    total_pinned_ram_experts++;
                                    total_pinned_ram_bytes += em.total_bytes;
                                } else {
                                    total_pageable_ram_experts++;
                                    total_pageable_ram_bytes += em.total_bytes;
                                }
                                if (ly.h_tp_vram_g) {
                                    ly.h_tp_vram_g[e] = 0;
                                    ly.h_tp_vram_u[e] = 0;
                                    ly.h_tp_vram_d[e] = 0;
                                }
                                if (ly.h_in_vram) ly.h_in_vram[e] = 0u;
                                ch.slot_expert[static_cast<size_t>(s)] = -1;
                            }
                        } else {
                            // Emergency Cold-NVMe fallback if host alloc failed
                            if (!ensure_shard_open(l)) {
                                throw std::runtime_error("Cold-NVMe fallback shard open failed on layer " + std::to_string(l));
                            }
                            max_expert_blob_bytes = std::max(max_expert_blob_bytes, ly.expert_blob_bytes);
                            if (!nvme_bounce_buf) init_nvme_bounce(max_expert_blob_bytes);
                            for (int s = 0; s < ch.slot_count; ++s) {
                                const int e = ch.slot_expert[static_cast<size_t>(s)];
                                if (e < 0 || e >= kNumExperts || !ly.meta[e].in_vram) continue;
                                auto& em = ly.meta[e];
                                em.in_vram = false;
                                em.in_ram = false;
                                em.vram_ptr = nullptr;
                                em.vram_chunk = -1;
                                em.vram_slot = -1;
                                em.host_ptr = nullptr;
                                em.host_pinned = false;
                                em.host_from_evict = false;
                                em.host_evict_slab_idx = -1;
                                total_vram_experts = (total_vram_experts > 0) ? (total_vram_experts - 1) : 0;
                                total_vram_bytes = (total_vram_bytes >= em.total_bytes) ? (total_vram_bytes - em.total_bytes) : 0;
                                total_nvme_experts++;
                                total_nvme_bytes += em.total_bytes;
                                if (ly.h_tp_vram_g) {
                                    ly.h_tp_vram_g[e] = 0;
                                    ly.h_tp_vram_u[e] = 0;
                                    ly.h_tp_vram_d[e] = 0;
                                }
                                if (ly.h_in_vram) ly.h_in_vram[e] = 0u;
                                ch.slot_expert[static_cast<size_t>(s)] = -1;
                            }
                        }
                    }
                } else {
                    // Direct Cold-NVMe fallback (RAM cap reached; read-only static EXL3 tensors already on disk -> 0 D2H, 0 sysRAM!)
                    if (!ensure_shard_open(l)) {
                        throw std::runtime_error("Cold-NVMe shard open failed during evict_vram_bytes on layer " + std::to_string(l));
                    }
                    max_expert_blob_bytes = std::max(max_expert_blob_bytes, ly.expert_blob_bytes);
                    if (!nvme_bounce_buf) init_nvme_bounce(max_expert_blob_bytes);
                    for (int s = 0; s < ch.slot_count; ++s) {
                        const int e = ch.slot_expert[static_cast<size_t>(s)];
                        if (e < 0 || e >= kNumExperts || !ly.meta[e].in_vram) continue;
                        auto& em = ly.meta[e];
                        em.in_vram = false;
                        em.in_ram = false;
                        em.vram_ptr = nullptr;
                        em.vram_chunk = -1;
                        em.vram_slot = -1;
                        em.host_ptr = nullptr;
                        em.host_pinned = false;
                        em.host_from_evict = false;
                        em.host_evict_slab_idx = -1;
                        total_vram_experts = (total_vram_experts > 0) ? (total_vram_experts - 1) : 0;
                        total_vram_bytes = (total_vram_bytes >= em.total_bytes) ? (total_vram_bytes - em.total_bytes) : 0;
                        total_nvme_experts++;
                        total_nvme_bytes += em.total_bytes;
                        if (ly.h_tp_vram_g) {
                            ly.h_tp_vram_g[e] = 0;
                            ly.h_tp_vram_u[e] = 0;
                            ly.h_tp_vram_d[e] = 0;
                        }
                        if (ly.h_in_vram) ly.h_in_vram[e] = 0u;
                        ch.slot_expert[static_cast<size_t>(s)] = -1;
                    }
                }
            }

            INKD_CUDA_CHECK(cudaFree(ch.ptr));
            ch.ptr = nullptr;
            ch.allocated = false;
            bytes_freed += ch.alloc_bytes;
            chunks_freed++;
            layer_dirty[l] = true;
        }

        for (int l = 0; l < kNumLayers; ++l) {
            if (layer_dirty[l]) {
                refresh_layer_vram_k2_mask(l);
                sync_layer_device_tables(l);
            }
        }
        stat_vram_chunks_evicted += chunks_freed;
        stat_vram_bytes_evicted += bytes_freed;
        fprintf(stderr,
                "[inkd-store] Evicted %zu VRAM chunk(s) (%.2f GiB freed, target=%.2f GiB) -> "
                "VRAM=%zu/%d (%.2f GiB) | RAM=%zu (%.2f GiB) | ColdNVMe=%zu (%.2f GiB)\n",
                chunks_freed, bytes_freed / double(1ull << 30), bytes_needed / double(1ull << 30),
                total_vram_experts, kNumLayers * kNumExperts, total_vram_bytes / double(1ull << 30),
                total_ram_experts, total_ram_bytes / double(1ull << 30),
                total_nvme_experts, total_nvme_bytes / double(1ull << 30));
        return bytes_freed;
    }

    // Dynamic VRAM reclaim: re-allocate previously evicted VRAM chunks up to `bytes_budget` (respecting
    // `safety_headroom_bytes` & `user_vram_cap_bytes`), re-populating each layer's hottest non-VRAM experts
    // from RAM or Cold-NVMe and consolidating/freeing temporary EvictedHostSlabs (0 host RAM leak!).
    size_t reclaim_vram_bytes(size_t bytes_budget) {
        if (bytes_budget == 0 || vram_chunks.empty()) return 0;
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
        reset_inflight_staging_state();

        size_t free_b = 0, total_b = 0;
        INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t avail = (free_b > safety_headroom_bytes) ? (free_b - safety_headroom_bytes) : 0ull;
        size_t eff_budget = std::min(bytes_budget, avail);
        if (user_vram_cap_bytes > 0) {
            const size_t cap_rem = (user_vram_cap_bytes > total_vram_bytes) ? (user_vram_cap_bytes - total_vram_bytes) : 0ull;
            eff_budget = std::min(eff_budget, cap_rem);
        }
        if (eff_budget == 0) return 0;

        std::vector<int> unalloc;
        unalloc.reserve(vram_chunks.size());
        for (size_t ci = 0; ci < vram_chunks.size(); ++ci) {
            const auto& ch = vram_chunks[ci];
            if (!ch.allocated && ch.alloc_bytes > 0 && ch.layer_idx >= 0 && ch.layer_idx < kNumLayers) {
                unalloc.push_back(static_cast<int>(ci));
            }
        }
        if (unalloc.empty()) return 0;
        // Precompute per-layer non-VRAM expert heat so partial-budget promotions always restore the hottest layers first!
        double layer_nonvram_score[kNumLayers] = {};
        uint64_t layer_nonvram_hits[kNumLayers] = {};
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& ly = layers[l];
            const uint64_t step = ly.dyn_step;
            double sc_sum = 0.0;
            uint64_t h_sum = 0;
            for (int e = 0; e < kNumExperts; ++e) {
                const auto& em = ly.meta[e];
                if (em.in_vram || em.total_bytes == 0) continue;
                const float eff = (em.score > 0.0f && step > em.last_step)
                                      ? em.score * decay99(step - em.last_step)
                                      : em.score;
                sc_sum += static_cast<double>(eff);
                h_sum += em.hits;
            }
            layer_nonvram_score[l] = sc_sum;
            layer_nonvram_hits[l] = h_sum;
        }
        // Reclaim warmest (lowest layer_chunk_idx) chunks evenly across all 48 layers, prioritizing highest-hit layers!
        std::sort(unalloc.begin(), unalloc.end(), [&](int a, int b) {
            const auto& ca = vram_chunks[static_cast<size_t>(a)];
            const auto& cb = vram_chunks[static_cast<size_t>(b)];
            if (loop_b5_pin_enabled) {
                const bool ab5 = (ca.layer_idx >= 30 && ca.layer_idx <= 35);
                const bool bb5 = (cb.layer_idx >= 30 && cb.layer_idx <= 35);
                if (ab5 != bb5) return ab5;  // Reclaim B5 (L30..35) chunks first!
            }
            if (ca.layer_chunk_idx != cb.layer_chunk_idx) return ca.layer_chunk_idx < cb.layer_chunk_idx;
            if (std::fabs(layer_nonvram_score[ca.layer_idx] - layer_nonvram_score[cb.layer_idx]) > 1e-6) {
                return layer_nonvram_score[ca.layer_idx] > layer_nonvram_score[cb.layer_idx];
            }
            if (layer_nonvram_hits[ca.layer_idx] != layer_nonvram_hits[cb.layer_idx]) {
                return layer_nonvram_hits[ca.layer_idx] > layer_nonvram_hits[cb.layer_idx];
            }
            return ca.layer_idx < cb.layer_idx;
        });

        bool layer_dirty[kNumLayers] = {};
        size_t bytes_reclaimed = 0;
        size_t chunks_reclaimed = 0;
        std::vector<uint8_t> nvme_tmp;

        for (int ci : unalloc) {
            auto& ch = vram_chunks[static_cast<size_t>(ci)];
            if (bytes_reclaimed + ch.alloc_bytes > eff_budget) continue;
            size_t cur_free = 0, cur_tot = 0;
            INKD_CUDA_CHECK(cudaMemGetInfo(&cur_free, &cur_tot));
            if (cur_free < ch.alloc_bytes + safety_headroom_bytes) continue;

            const int l = ch.layer_idx;
            auto& ly = layers[l];
            const uint64_t step = ly.dyn_step;

            struct ExpCand {
                int e;
                float eff_score;
                uint64_t hits;
                int initial_rank;
            };
            std::vector<ExpCand> ecands;
            ecands.reserve(kNumExperts);
            for (int e = 0; e < kNumExperts; ++e) {
                const auto& em = ly.meta[e];
                if (em.in_vram || em.total_bytes == 0 || em.total_bytes != ch.slot_bytes) continue;
                const float eff = (em.score > 0.0f && step > em.last_step)
                                      ? em.score * decay99(step - em.last_step)
                                      : em.score;
                ecands.push_back({e, eff, em.hits, em.initial_rank});
            }
            if (ecands.empty()) continue;

            std::sort(ecands.begin(), ecands.end(), [](const ExpCand& a, const ExpCand& b) {
                if (std::fabs(a.eff_score - b.eff_score) > 1e-6f) return a.eff_score > b.eff_score;
                if (a.hits != b.hits) return a.hits > b.hits;
                if (a.initial_rank != b.initial_rank) return a.initial_rank < b.initial_rank;
                return a.e < b.e;
            });

            uint8_t* new_ptr = nullptr;
            cudaError_t merr = cudaMalloc(&new_ptr, ch.alloc_bytes);
            if (merr != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            ch.ptr = new_ptr;
            ch.allocated = true;
            ch.slot_expert.assign(static_cast<size_t>(ch.slot_count), -1);

            const int n_fill = std::min(ch.slot_count, static_cast<int>(ecands.size()));
            for (int s = 0; s < n_fill; ++s) {
                const int e = ecands[static_cast<size_t>(s)].e;
                auto& em = ly.meta[e];
                uint8_t* dst_vram = ch.ptr + static_cast<size_t>(s) * ch.slot_bytes;
                if (em.host_ptr != nullptr) {
                    INKD_CUDA_CHECK(cudaMemcpy(dst_vram, em.host_ptr, em.total_bytes, cudaMemcpyHostToDevice));
                    const bool was_pinned = is_expert_host_pinned(ly, em);
                    total_ram_experts = (total_ram_experts > 0) ? (total_ram_experts - 1) : 0;
                    total_ram_bytes = (total_ram_bytes >= em.total_bytes) ? (total_ram_bytes - em.total_bytes) : 0;
                    if (was_pinned) {
                        total_pinned_ram_experts = (total_pinned_ram_experts > 0) ? (total_pinned_ram_experts - 1) : 0;
                        total_pinned_ram_bytes = (total_pinned_ram_bytes >= em.total_bytes) ? (total_pinned_ram_bytes - em.total_bytes) : 0;
                    } else {
                        total_pageable_ram_experts = (total_pageable_ram_experts > 0) ? (total_pageable_ram_experts - 1) : 0;
                        total_pageable_ram_bytes = (total_pageable_ram_bytes >= em.total_bytes) ? (total_pageable_ram_bytes - em.total_bytes) : 0;
                    }
                    if (em.host_from_evict) {
                        if (em.host_evict_slab_idx >= 0 &&
                            static_cast<size_t>(em.host_evict_slab_idx) < evict_host_slabs.size()) {
                            evict_host_slabs[static_cast<size_t>(em.host_evict_slab_idx)].ref_count--;
                        }
                    } else {
                        ly.free_perm_host_slots.push_back(FreePermHostSlot{em.host_ptr, was_pinned, em.total_bytes});
                    }
                } else {
                    if (nvme_tmp.size() < em.total_bytes) nvme_tmp.resize(em.total_bytes);
                    read_nvme_expert_into_buf(l, e, nvme_tmp.data());
                    INKD_CUDA_CHECK(cudaMemcpy(dst_vram, nvme_tmp.data(), em.total_bytes, cudaMemcpyHostToDevice));
                    total_nvme_experts = (total_nvme_experts > 0) ? (total_nvme_experts - 1) : 0;
                    total_nvme_bytes = (total_nvme_bytes >= em.total_bytes) ? (total_nvme_bytes - em.total_bytes) : 0;
                }
                em.in_vram = true;
                em.in_ram = false;
                em.vram_ptr = dst_vram;
                em.host_ptr = nullptr;
                em.host_pinned = false;
                em.host_from_evict = false;
                em.host_evict_slab_idx = -1;
                em.vram_chunk = ci;
                em.vram_slot = s;
                ch.slot_expert[static_cast<size_t>(s)] = e;
                if (ly.h_tp_vram_g) {
                    ly.h_tp_vram_g[e] = reinterpret_cast<int64_t>(dst_vram + em.off_g);
                    ly.h_tp_vram_u[e] = reinterpret_cast<int64_t>(dst_vram + em.off_u);
                    ly.h_tp_vram_d[e] = reinterpret_cast<int64_t>(dst_vram + em.off_d);
                }
                if (ly.h_in_vram) ly.h_in_vram[e] = 1u;
                total_vram_experts++;
                total_vram_bytes += em.total_bytes;
            }

            // Consolidate any freed permanent host slots of matching size class into remaining temp-evict experts -> 0 host RAM leak!
            auto pop_matching_perm = [&](size_t need_bytes, FreePermHostSlot& out_slot) -> bool {
                for (size_t fi = ly.free_perm_host_slots.size(); fi > 0; --fi) {
                    if (ly.free_perm_host_slots[fi - 1].nbytes == need_bytes) {
                        out_slot = ly.free_perm_host_slots[fi - 1];
                        ly.free_perm_host_slots[fi - 1] = ly.free_perm_host_slots.back();
                        ly.free_perm_host_slots.pop_back();
                        return true;
                    }
                }
                return false;
            };
            for (int e = 0; e < kNumExperts && !ly.free_perm_host_slots.empty(); ++e) {
                auto& em = ly.meta[e];
                if (!em.in_ram || !em.host_from_evict || em.host_ptr == nullptr) continue;
                FreePermHostSlot dst_slot{};
                if (!pop_matching_perm(em.total_bytes, dst_slot)) continue;
                std::memcpy(dst_slot.ptr, em.host_ptr, em.total_bytes);
                const bool old_pinned = em.host_pinned;
                if (old_pinned != dst_slot.is_pinned) {
                    if (old_pinned) {
                        total_pinned_ram_experts = (total_pinned_ram_experts > 0) ? (total_pinned_ram_experts - 1) : 0;
                        total_pinned_ram_bytes = (total_pinned_ram_bytes >= em.total_bytes) ? (total_pinned_ram_bytes - em.total_bytes) : 0;
                        total_pageable_ram_experts++;
                        total_pageable_ram_bytes += em.total_bytes;
                    } else {
                        total_pageable_ram_experts = (total_pageable_ram_experts > 0) ? (total_pageable_ram_experts - 1) : 0;
                        total_pageable_ram_bytes = (total_pageable_ram_bytes >= em.total_bytes) ? (total_pageable_ram_bytes - em.total_bytes) : 0;
                        total_pinned_ram_experts++;
                        total_pinned_ram_bytes += em.total_bytes;
                    }
                }
                if (em.host_evict_slab_idx >= 0 &&
                    static_cast<size_t>(em.host_evict_slab_idx) < evict_host_slabs.size()) {
                    evict_host_slabs[static_cast<size_t>(em.host_evict_slab_idx)].ref_count--;
                }
                em.host_ptr = dst_slot.ptr;
                em.host_pinned = dst_slot.is_pinned;
                em.host_from_evict = false;
                em.host_evict_slab_idx = -1;
            }
            // Also promote any temporary ColdNVMe experts into leftover matching permanent host slots -> keeps ColdNVMe=0!
            for (int e = 0; e < kNumExperts && !ly.free_perm_host_slots.empty(); ++e) {
                auto& em = ly.meta[e];
                if (em.in_vram || em.in_ram || em.total_bytes == 0) continue;
                FreePermHostSlot dst_slot{};
                if (!pop_matching_perm(em.total_bytes, dst_slot)) continue;
                read_nvme_expert_into_buf(l, e, dst_slot.ptr);
                em.in_ram = true;
                em.host_ptr = dst_slot.ptr;
                em.host_pinned = dst_slot.is_pinned;
                em.host_from_evict = false;
                em.host_evict_slab_idx = -1;
                total_nvme_experts = (total_nvme_experts > 0) ? (total_nvme_experts - 1) : 0;
                total_nvme_bytes = (total_nvme_bytes >= em.total_bytes) ? (total_nvme_bytes - em.total_bytes) : 0;
                total_ram_experts++;
                total_ram_bytes += em.total_bytes;
                if (dst_slot.is_pinned) {
                    total_pinned_ram_experts++;
                    total_pinned_ram_bytes += em.total_bytes;
                } else {
                    total_pageable_ram_experts++;
                    total_pageable_ram_bytes += em.total_bytes;
                }
            }
            release_zero_ref_evict_slabs();
            bytes_reclaimed += ch.alloc_bytes;
            chunks_reclaimed++;
            layer_dirty[l] = true;
        }

        for (int l = 0; l < kNumLayers; ++l) {
            if (layer_dirty[l]) {
                refresh_layer_vram_k2_mask(l);
                sync_layer_device_tables(l);
            }
        }
        // If zero experts remain on ColdNVMe/PageableRAM after full reclaim, release temporary bounce ring (0.48 GiB)!
        if (total_nvme_experts == 0 && total_pageable_ram_experts == 0 && nvme_bounce_buf != nullptr) {
            bounce_pool.shutdown();
            cudaFreeHost(nvme_bounce_buf);
            nvme_bounce_buf = nullptr;
            for (int s = 0; s < kNvmeBounceSlots; ++s) {
                if (nvme_slot_ev[s]) { cudaEventDestroy(nvme_slot_ev[s]); nvme_slot_ev[s] = nullptr; }
                nvme_slot_in_flight[s] = false;
            }
            nvme_slot_stride = 0;
            nvme_bounce_slots = 0;
        }
        stat_vram_chunks_reclaimed += chunks_reclaimed;
        stat_vram_bytes_reclaimed += bytes_reclaimed;
        if (chunks_reclaimed > 0) {
            fprintf(stderr,
                    "[inkd-store] Reclaimed %zu VRAM chunk(s) (+%.2f GiB) -> "
                    "VRAM=%zu/%d (%.2f GiB) | RAM=%zu (%.2f GiB) | ColdNVMe=%zu (%.2f GiB)\n",
                    chunks_reclaimed, bytes_reclaimed / double(1ull << 30),
                    total_vram_experts, kNumLayers * kNumExperts, total_vram_bytes / double(1ull << 30),
                    total_ram_experts, total_ram_bytes / double(1ull << 30),
                    total_nvme_experts, total_nvme_bytes / double(1ull << 30));
        }
        return bytes_reclaimed;
    }

    // Symmetric public aliases for Elastic Bank-1 VRAM lending & live idle re-promotion:
    //   - evict_vram_chunks(needed_bytes): demotes lowest-hit VRAM expert chunks VRAM -> PinnedRAM
    //   - promote_vram_chunks(budget_bytes): restores highest-hit evicted expert chunks PinnedRAM -> VRAM
    //     atomically updating device placement tables (d_tp_vram_* / d_in_vram) while respecting vram_headroom!
    size_t evict_vram_chunks(size_t needed_bytes) {
        return evict_vram_bytes(needed_bytes);
    }

    size_t promote_vram_chunks(size_t budget_bytes) {
        return reclaim_vram_bytes(budget_bytes);
    }

    void dump_hot_map(const std::string& out_path) const {
        std::ofstream ofs(out_path);
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kNumExperts; ++e) {
                const uint64_t th = layers[l].meta[e].token_hits;
                ofs << l << " " << e << " " << (th > 0 ? th : layers[l].meta[e].hits) << "\n";
            }
        }
        fprintf(stderr, "[inkd-store] Dumped exact per-token expert hit map -> %s\n", out_path.c_str());
    }
};

}  // namespace inkd
