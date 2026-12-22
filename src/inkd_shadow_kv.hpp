#pragma once
// 100% Bit-Exact Lossless ShadowKV + 8L GQA-8 DSA Page Manager for Blackwell sm_120a (inkd).
//
// Architecture:
//   - Keeps full-context DSA Lightning Indexer (`d_dsa_idx_k/ks/ksum/vsum`) in VRAM (~2.19 GiB @ 1M, ~4.38 GiB @ 2M),
//     growing lazily via inkd_v2_dynkv tiers (`128K -> 262K -> 524K -> 1M -> 2M`).
//   - Replaces full-VRAM Global FP8 K/V (`16.25 GiB @ 1M`, `32.5 GiB @ 2M`) with:
//       1) Fixed-size per-KV-head GPU Hot KV Pool (`cache_tokens`, default 49,152 -> 12,288 4-tok pages/head = ~0.78 GiB VRAM / 8L)
//          using contiguous 1,040 B `ShadowHeadPage` entries (`[4, 128]` K + `[4, 128]` V + `[4]` ksf + `[4]` vsf).
//       2) Lazy Pinned+Mapped Host RAM Cold KV Slabs (`16,384` tokens = 4,096 4-tok pages = `32.5 MiB/slab/layer` = `260 MiB/8L`),
//          allocated on demand ONLY as `cur_pos` grows and freed cleanly on `reset()` / `SHRINK_KV`.
//       3) Per-KV-head GPU Page Table `d_page_table[g][8][max_pages]` (`-1` if cold, else `gpu_slot in [0, num_gpu_pages)`)
//          + 1-instruction `__ffs` Bitmask Clock-LRU state on GPU for ZERO CPU-GPU roundtrip stalls!
//       4) 8-CTA Parallel Miss Planner (`ink_shadow_gpu_plan_misses`, up to 4,096 misses/head via dynamic smem)
//          + 384-CTA Blackwell PCIe5 Pull (`ink_shadow_gpu_pull_dynamic`)
//          + Async Overlapped D2H Mirroring on `d2h_stream` (`ink_shadow_gpu_mirror_d2h`).
//       5) Also retains mapped host miss-collector (`ink_shadow_collect_misses` + zero-sleep spin handoff) for diagnostics.
//       6) Overflow zero-copy direct-read fallback via `d_host_slabs[g]`: even if a pathological step or giant prefill
//          tile references more unique pages than `num_gpu_pages`, unpromoted pages are read seamlessly from mapped
//          pinned host slabs with 0 bit diffs and zero possibility of eviction deadlock!
//   - Compiles cleanly under both g++ (host .cpp TUs) and nvcc (.cu TUs) with identical ABI layout!

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkd {

static constexpr int kShadowNumGlobalLayers = 8;
static constexpr int kShadowKvHeads         = 8;
static constexpr int kShadowHeadDim         = 128;
static constexpr int kShadowPageSize        = 8;
static constexpr int kShadowPageShift       = 3;
static constexpr int kShadowPageMask        = kShadowPageSize - 1;       // 7
static constexpr int kShadowSlabTokens      = 16384;
static constexpr int kShadowSlabPages       = kShadowSlabTokens / kShadowPageSize;  // 2048
static constexpr int kShadowSlabPageShift   = 11;
static constexpr int kShadowSlabPageMask    = kShadowSlabPages - 1;      // 2047
static constexpr int kShadowWSink           = 64;                        // 8 pages
static constexpr int kShadowWLocal          = 4096;                      // 512 pages
static constexpr int kShadowWLocalPinPad    = 64;   // +64 tokens (8 pages) keeps kDsaPrefixBlk=1024 prefix-sum reads 100% VRAM-hot!
static constexpr int kShadowMinCacheTokens  = 8192; // >= 1,024 8-tok pages/head (fits sink=8 + local+pad=520 + 496 LRU pages)
static constexpr int kShadowMaxCacheTokens  = 262144; // <= 32,768 8-tok pages/head -> exact 1,024-word O(1) bitmask Clock-LRU!
static constexpr int kShadowDefaultCacheTokens = 98304; // 12,288 8-tok pages/head -> ~1.56 GiB / 8L, 0 paging <= 96K!
static constexpr int kShadowMaxMissPerHead  = 4096;
static constexpr int kShadowMissHtSize      = 8192; // Open-addressing load factor <= 0.50 at 4,096 misses/head!
static constexpr uint32_t kShadowMissHtMask = kShadowMissHtSize - 1;
static constexpr int kShadowBmMaxSlots      = kShadowMaxCacheTokens / kShadowPageSize;  // 32768
static constexpr int kShadowMaxBmWords      = kShadowBmMaxSlots / 32;                   // 1024 uint32s = 4 KiB/head
static constexpr int kShadowBmWords         = kShadowMaxBmWords;
static constexpr int kShadowPullGrid        = 384;  // 2 CTAs/SM across Blackwell RTX PRO 6000 -> saturates PCIe5!
static constexpr int kMtpShadowGlobalWin    = 4096; // Cap MTP L2 BF16 KV window when ShadowKV active (saves 4-8 GiB!)

static_assert((1 << kShadowPageShift) == kShadowPageSize, "kShadowPageShift mismatch");
static_assert((1 << kShadowSlabPageShift) == kShadowSlabPages, "kShadowSlabPageShift mismatch");

// Contiguous per-(layer, kv_head, page) storage shared identically by GPU hot pool and Host pinned slabs!
// 8 KV heads * 2,080 B = 16,640 B per 8-token global page; 2,048 pages = 32.5 MiB/slab/layer = 260 MiB/8L.
// 2,080 B = 130 uint4s -> 100% 128-thread warp coalesced PCIe5 TLP burst (2-3x faster H2D than page=4!).
struct alignas(16) ShadowHeadPage {
    __nv_fp8_e4m3 k[kShadowPageSize][kShadowHeadDim];  // 1,024 B (offset 0)
    __nv_fp8_e4m3 v[kShadowPageSize][kShadowHeadDim];  // 1,024 B (offset 1,024)
    half          ksf[kShadowPageSize];                //    16 B (offset 2,048)
    half          vsf[kShadowPageSize];                //    16 B (offset 2,064)
};
static_assert(sizeof(ShadowHeadPage) == 2080, "ShadowHeadPage must be exactly 2080 bytes");
static_assert((sizeof(ShadowHeadPage) % 16) == 0, "ShadowHeadPage must be 16-byte aligned for uint4/cp.async");
static constexpr int kShadowHeadPageUint4s = sizeof(ShadowHeadPage) / 16;  // 130 uint4s

// Single page transfer descriptor executed by `ink_shadow_gpu_pull_dynamic`.
struct alignas(16) ShadowPullOp {
    const ShadowHeadPage* src;  // device-accessible mapped host slab page
    ShadowHeadPage*       dst;  // GPU hot pool slot
};

// Device-resident per-layer Clock-LRU bitmask state (~36 KiB/layer!).
struct ShadowGpuLruState {
    int32_t*  slot_to_page = nullptr;  // [8, num_gpu_pages], -1 if free
    uint32_t* free_bm      = nullptr;  // [8, bm_words], 1 = slot is free
    uint32_t* pin_bm       = nullptr;  // [8, bm_words], 1 = slot is pinned (W_sink or W_local)
    uint32_t* ref_bm       = nullptr;  // [8, bm_words], 1 = Clock-LRU second-chance bit
    uint32_t* dirty_bm     = nullptr;  // [8, bm_words], 1 = partial tail page not yet mirrored to host
    int32_t*  clock_hand   = nullptr;  // [8], next slot index [0, num_gpu_pages)
};

// Host-mapped packet populated by diagnostic `ink_shadow_collect_misses` for zero-sleep CPU spin handoff.
struct alignas(64) MappedShadowPacket {
    int32_t  n_miss[kShadowKvHeads];
    int32_t  n_hit[kShadowKvHeads];
    int32_t  miss_pages[kShadowKvHeads][kShadowMaxMissPerHead];
    uint64_t ready_seq;
};

// Device-side atomic counters: [0]=hits, [1]=misses, [2]=evictions, [3]=overflow, [4]=h2d_pages, [5]=d2h_pages
static constexpr int kShadowStatCount = 6;

#ifdef __CUDACC__

__device__ __forceinline__ const ShadowHeadPage* shadow_resolve_page_const(
    const ShadowHeadPage* __restrict__ gpu_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    int kvh,
    int pos,
    int num_gpu_pages,
    int max_pages
) {
    const int page_id = pos >> kShadowPageShift;
    const int gpu_p = page_table[static_cast<size_t>(kvh) * max_pages + page_id];
    if (gpu_p >= 0) {
        return gpu_pool + static_cast<size_t>(kvh) * num_gpu_pages + gpu_p;
    }
    const ShadowHeadPage* slab = host_slabs[page_id >> kShadowSlabPageShift];
    return slab + static_cast<size_t>(kvh) * kShadowSlabPages + (page_id & kShadowSlabPageMask);
}

__device__ __forceinline__ ShadowHeadPage* shadow_resolve_page_mut(
    ShadowHeadPage* __restrict__ gpu_pool,
    const int32_t* __restrict__ page_table,
    ShadowHeadPage* const* __restrict__ host_slabs,
    int kvh,
    int pos,
    int num_gpu_pages,
    int max_pages
) {
    const int page_id = pos >> kShadowPageShift;
    const int gpu_p = page_table[static_cast<size_t>(kvh) * max_pages + page_id];
    if (gpu_p >= 0) {
        return gpu_pool + static_cast<size_t>(kvh) * num_gpu_pages + gpu_p;
    }
    ShadowHeadPage* slab = host_slabs[page_id >> kShadowSlabPageShift];
    return slab + static_cast<size_t>(kvh) * kShadowSlabPages + (page_id & kShadowSlabPageMask);
}

__device__ __forceinline__ uint32_t shadow_word_valid_mask(int w, int num_gpu_pages) {
    const int rem = num_gpu_pages - (w << 5);
    if (rem >= 32) return 0xFFFFFFFFu;
    if (rem <= 0)  return 0u;
    return (1u << rem) - 1u;
}

// 1-instruction `__ffs` Bitmask Clock-LRU slot selector: 100% SHARED-MEMORY ONLY (ZERO global memory access, ZERO modulo!).
__device__ __forceinline__ int shadow_pick_slot_bm(
    uint32_t* s_free_bm,
    const uint32_t* s_pin_bm,
    uint32_t* s_ref_bm,
    const uint32_t* s_dirty_bm,
    uint32_t* s_protect_bm,
    int& hand,
    int& free_word_hint,
    int num_gpu_pages,
    int bm_words,
    int& evicted_cnt
) {
    // Fast Path 1: Free slot via __ffs (O(1) hint; skips completely once free_word_hint >= bm_words!)
    while (free_word_hint < bm_words) {
        const uint32_t fm = s_free_bm[free_word_hint] & shadow_word_valid_mask(free_word_hint, num_gpu_pages);
        if (fm != 0u) {
            const int bit = __ffs(fm) - 1;
            const int s = (free_word_hint << 5) | bit;
            s_free_bm[free_word_hint] &= ~(1u << bit);
            s_ref_bm[free_word_hint] |= (1u << bit);
            s_protect_bm[free_word_hint] |= (1u << bit);
            return s;
        }
        free_word_hint++;
    }
    // Fast Path 2: Exact Second-Chance Clock-LRU across 32-slot words (ZERO integer modulo!)
    int w = hand >> 5;
    const int start_b = hand & 31;
    const int total_steps = 2 * bm_words + 1;
    for (int step = 0; step < total_steps; ++step) {
        const uint32_t vmask = shadow_word_valid_mask(w, num_gpu_pages);
        uint32_t slice = vmask;
        if (step == 0 && start_b > 0) {
            slice &= ~((1u << start_b) - 1u);
        }
        const uint32_t blocked = s_pin_bm[w] | s_dirty_bm[w] | s_protect_bm[w];
        const uint32_t unblocked = slice & (~blocked);
        const uint32_t cand = unblocked & (~s_ref_bm[w]);
        if (cand != 0u) {
            const int bit = __ffs(cand) - 1;
            const uint32_t prior_mask = unblocked & ((1u << bit) - 1u);
            s_ref_bm[w] &= ~prior_mask;
            const int s = (w << 5) | bit;
            s_ref_bm[w] |= (1u << bit);
            s_protect_bm[w] |= (1u << bit);
            hand = (s + 1 < num_gpu_pages) ? (s + 1) : 0;
            evicted_cnt++;
            return s;
        }
        s_ref_bm[w] &= ~unblocked;
        if (++w == bm_words) w = 0;
    }
    return -1;
}

// 8-CTA GPU Prepare-Write Kernel (only launched once every 4 decode tokens or per prefill chunk!):
//   1) Unpins pages from [prev_loc_lo..prev_loc_hi] outside [0..sink_hi] U [loc_lo..loc_hi]
//      (flushing any dirty partial page directly to mapped host slab first!).
//   2) Pre-pins all already-resident pages in [0..sink_hi] U [loc_lo..loc_hi].
//   3) Allocates GPU slots via Bitmask Clock-LRU for newly entered pages, restoring from host slab if needed!
//   4) Updates `dirty_bm` for the written pages.
__global__ void __launch_bounds__(128) ink_shadow_gpu_prepare_write(
    ShadowHeadPage* __restrict__ d_pool,
    int32_t* __restrict__ d_page_table,
    ShadowHeadPage* const* __restrict__ d_host_slabs,
    ShadowGpuLruState lru,
    unsigned long long* __restrict__ d_stats,
    int prev_loc_lo, int prev_loc_hi,
    int sink_hi,
    int loc_lo, int loc_hi,
    int p_write_lo, int p_write_hi,
    int pos_lo_off,
    int max_written_page,
    int tail_will_mirror,
    int num_gpu_pages,
    int max_pages,
    int bm_words
) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_free_bm[kShadowMaxBmWords];
    __shared__ uint32_t s_pin_bm[kShadowMaxBmWords];
    __shared__ uint32_t s_ref_bm[kShadowMaxBmWords];
    __shared__ uint32_t s_dirty_bm[kShadowMaxBmWords];
    __shared__ uint32_t s_protect_bm[kShadowMaxBmWords];
    __shared__ int32_t  s_copy_src_pg[64];
    __shared__ int32_t  s_copy_dst_sl[64];
    __shared__ int32_t  s_copy_dir[64];  // 0 = D2H flush, 1 = H2D restore
    __shared__ int32_t  s_n_copies;
    __shared__ int32_t  s_cursor;

    const size_t bm_off = static_cast<size_t>(kvh) * bm_words;
    for (int w = tid; w < bm_words; w += 128) {
        s_free_bm[w]    = lru.free_bm[bm_off + w];
        s_pin_bm[w]     = lru.pin_bm[bm_off + w];
        s_ref_bm[w]     = lru.ref_bm[bm_off + w];
        s_dirty_bm[w]   = lru.dirty_bm[bm_off + w];
        s_protect_bm[w] = 0u;
    }
    if (tid == 0) s_n_copies = 0;
    __syncthreads();

    int32_t* pt_head = d_page_table + static_cast<size_t>(kvh) * max_pages;
    int32_t* s2p     = lru.slot_to_page + static_cast<size_t>(kvh) * num_gpu_pages;
    ShadowHeadPage* pool_head = d_pool + static_cast<size_t>(kvh) * num_gpu_pages;

    auto flush_pending_copies = [&]() {
        __syncthreads();
        const int nc = s_n_copies;
        for (int c = 0; c < nc; ++c) {
            const int pg  = s_copy_src_pg[c];
            const int sl  = s_copy_dst_sl[c];
            const int dir = s_copy_dir[c];
            ShadowHeadPage* host_pg = d_host_slabs[pg >> kShadowSlabPageShift] +
                                      static_cast<size_t>(kvh) * kShadowSlabPages + (pg & kShadowSlabPageMask);
            ShadowHeadPage* gpu_pg  = pool_head + sl;
            const uint4* src4 = reinterpret_cast<const uint4*>(dir ? host_pg : gpu_pg);
            uint4*       dst4 = reinterpret_cast<uint4*>(dir ? gpu_pg : host_pg);
            for (int i = tid; i < kShadowHeadPageUint4s; i += 128) {
                dst4[i] = src4[i];
            }
        }
        __syncthreads();
        if (tid == 0) s_n_copies = 0;
        __syncthreads();
    };

    // Phase 1: Unpin expired local pages (ONLY the expired sub-ranges outside [0..sink_hi] U [loc_lo..loc_hi]!)
    auto unpin_range = [&](int u_lo, int u_hi) {
        if (u_hi < u_lo) return;
        if (tid == 0) s_cursor = u_lo;
        __syncthreads();
        while (s_cursor <= u_hi) {
            if (tid == 0) {
                while (s_cursor <= u_hi && s_n_copies < 64) {
                    const int p = s_cursor++;
                    if (p <= sink_hi || (p >= loc_lo && p <= loc_hi)) continue;
                    const int s = pt_head[p];
                    if (s >= 0) {
                        const uint32_t mask = 1u << (s & 31);
                        if ((s_dirty_bm[s >> 5] & mask) != 0u) {
                            const int ci = s_n_copies++;
                            s_copy_src_pg[ci] = p;
                            s_copy_dst_sl[ci] = s;
                            s_copy_dir[ci] = 0;  // D2H flush
                            s_dirty_bm[s >> 5] &= ~mask;
                        }
                        s_pin_bm[s >> 5] &= ~mask;
                    }
                }
            }
            flush_pending_copies();
        }
    };
    if (prev_loc_hi >= prev_loc_lo) {
        if (prev_loc_lo < loc_lo) {
            unpin_range(prev_loc_lo, min(prev_loc_hi, loc_lo - 1));
        }
        if (prev_loc_hi > loc_hi) {
            unpin_range(max(prev_loc_lo, loc_hi + 1), prev_loc_hi);
        }
    }

    // Phase 2: 128-thread parallel pre-pin of all already-resident pages in [0..sink_hi] U [loc_lo..loc_hi]
    auto pre_pin_parallel = [&](int lo, int hi) {
        for (int p = lo + tid; p <= hi; p += 128) {
            const int s = pt_head[p];
            if (s >= 0) {
                const uint32_t mask = 1u << (s & 31);
                atomicOr(&s_pin_bm[s >> 5], mask);
                atomicOr(&s_ref_bm[s >> 5], mask);
                atomicOr(&s_protect_bm[s >> 5], mask);
            }
        }
    };
    if (sink_hi >= 0) pre_pin_parallel(0, sink_hi);
    pre_pin_parallel(loc_lo, loc_hi);
    __syncthreads();

    // Phase 3: 128-thread warp-ballot scan + allocate ONLY missing pages in [0..sink_hi] U [loc_lo..loc_hi]
    __shared__ uint32_t s_miss_mask[4];
    int hand = lru.clock_hand[kvh];
    int free_hint = 0;
    int evicts = 0;
    int h2d_restores = 0;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto map_range = [&](int lo, int hi) {
        for (int p0 = lo; p0 <= hi; p0 += 128) {
            const int p = p0 + tid;
            const bool is_miss = (p <= hi) && (pt_head[p] < 0);
            const uint32_t wmask = __ballot_sync(0xffffffffu, is_miss);
            if (lane == 0) s_miss_mask[warp] = wmask;
            __syncthreads();
            if ((s_miss_mask[0] | s_miss_mask[1] | s_miss_mask[2] | s_miss_mask[3]) == 0u) {
                __syncthreads();
                continue;
            }
            for (int w = 0; w < 4; ++w) {
                uint32_t m = s_miss_mask[w];
                while (m != 0u) {
                    if (tid == 0) {
                        while (m != 0u && s_n_copies < 64) {
                            const int bit = __ffs(static_cast<int>(m)) - 1;
                            m &= ~(1u << bit);
                            const int mp = p0 + (w << 5) + bit;
                            if (pt_head[mp] >= 0) continue;
                            const int s = shadow_pick_slot_bm(
                                s_free_bm, s_pin_bm, s_ref_bm, s_dirty_bm, s_protect_bm,
                                hand, free_hint, num_gpu_pages, bm_words, evicts);
                            if (s < 0) continue;
                            const int old_p = s2p[s];
                            if (old_p >= 0) pt_head[old_p] = -1;
                            s2p[s] = mp;
                            pt_head[mp] = s;
                            s_pin_bm[s >> 5] |= (1u << (s & 31));
                            const bool need_restore =
                                (mp <= max_written_page) &&
                                ((mp < p_write_lo) || (mp == p_write_lo && pos_lo_off != 0));
                            if (need_restore && d_host_slabs[mp >> kShadowSlabPageShift] != nullptr) {
                                const int ci = s_n_copies++;
                                s_copy_src_pg[ci] = mp;
                                s_copy_dst_sl[ci] = s;
                                s_copy_dir[ci] = 1;  // H2D restore
                                h2d_restores++;
                            }
                        }
                        s_miss_mask[w] = m;
                    }
                    flush_pending_copies();
                    m = s_miss_mask[w];
                }
            }
        }
    };
    if (sink_hi >= 0) map_range(0, sink_hi);
    map_range(loc_lo, loc_hi);

    // Phase 4: Mark dirty_bm for written pages (cleared immediately for pages that will be mirrored right after prep!)
    if (tid == 0) {
        for (int p = p_write_lo; p <= p_write_hi; ++p) {
            const int s = pt_head[p];
            if (s < 0) continue;
            const bool mirrored_now = (p < p_write_hi) || (tail_will_mirror != 0);
            if (mirrored_now) {
                s_dirty_bm[s >> 5] &= ~(1u << (s & 31));
            } else {
                s_dirty_bm[s >> 5] |= (1u << (s & 31));
            }
        }
        lru.clock_hand[kvh] = hand;
        if (evicts > 0) atomicAdd(&d_stats[2], static_cast<unsigned long long>(evicts));
        if (h2d_restores > 0) atomicAdd(&d_stats[4], static_cast<unsigned long long>(h2d_restores));
    }
    __syncthreads();

    for (int w = tid; w < bm_words; w += 128) {
        lru.free_bm[bm_off + w]  = s_free_bm[w];
        lru.pin_bm[bm_off + w]   = s_pin_bm[w];
        lru.ref_bm[bm_off + w]   = s_ref_bm[w];
        lru.dirty_bm[bm_off + w] = s_dirty_bm[w];
    }
}

// Async D2H mirror kernel run on `d2h_stream` (100% overlapped with Attention + MoE!).
// Grid: (n_pages, 8), Block: 128
__global__ void __launch_bounds__(128) ink_shadow_gpu_mirror_d2h(
    const ShadowHeadPage* __restrict__ d_pool,
    const int32_t* __restrict__ d_page_table,
    ShadowHeadPage* const* __restrict__ d_host_slabs,
    int p_start,
    int num_gpu_pages,
    int max_pages
) {
    const int p = p_start + blockIdx.x;
    const int kvh = blockIdx.y;
    const int s = d_page_table[static_cast<size_t>(kvh) * max_pages + p];
    if (s < 0) return;  // overflow page was already written directly to mapped host slab by prep!
    const ShadowHeadPage* src = d_pool + static_cast<size_t>(kvh) * num_gpu_pages + s;
    ShadowHeadPage* dst = d_host_slabs[p >> kShadowSlabPageShift] +
                          static_cast<size_t>(kvh) * kShadowSlabPages + (p & kShadowSlabPageMask);
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4*       dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < kShadowHeadPageUint4s; i += 128) {
        dst4[i] = src4[i];
    }
}

// Flush all dirty partial tail pages to host slabs (used on explicit flush_all_dirty_to_host() and truncate_to()).
// Grid: (8), Block: 128
__global__ void __launch_bounds__(128) ink_shadow_gpu_flush_dirty(
    const ShadowHeadPage* __restrict__ d_pool,
    ShadowHeadPage* const* __restrict__ d_host_slabs,
    ShadowGpuLruState lru,
    int num_gpu_pages,
    int bm_words
) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t bm_off = static_cast<size_t>(kvh) * bm_words;
    const int32_t* s2p = lru.slot_to_page + static_cast<size_t>(kvh) * num_gpu_pages;
    const ShadowHeadPage* pool_head = d_pool + static_cast<size_t>(kvh) * num_gpu_pages;
    for (int w = 0; w < bm_words; ++w) {
        uint32_t dm = lru.dirty_bm[bm_off + w];
        while (dm != 0u) {
            const int bit = __ffs(dm) - 1;
            dm &= ~(1u << bit);
            const int s = (w << 5) | bit;
            const int p = s2p[s];
            if (p >= 0 && d_host_slabs[p >> kShadowSlabPageShift] != nullptr) {
                const ShadowHeadPage* src = pool_head + s;
                ShadowHeadPage* dst = d_host_slabs[p >> kShadowSlabPageShift] +
                                      static_cast<size_t>(kvh) * kShadowSlabPages + (p & kShadowSlabPageMask);
                const uint4* src4 = reinterpret_cast<const uint4*>(src);
                uint4*       dst4 = reinterpret_cast<uint4*>(dst);
                for (int i = tid; i < kShadowHeadPageUint4s; i += 128) dst4[i] = src4[i];
            }
        }
        __syncthreads();
        if (tid == 0) lru.dirty_bm[bm_off + w] = 0u;
    }
}

// Invalidate all GPU pool mappings strictly beyond `last_kept_page` and clear pin/dirty bitmasks
// (preserving resident hot pages <= last_kept_page intact for instant multi-turn checkpoint rollback!).
// Grid: (8), Block: 128
__global__ void __launch_bounds__(128) ink_shadow_gpu_truncate(
    int32_t* __restrict__ d_page_table,
    ShadowGpuLruState lru,
    int last_kept_page,
    int num_gpu_pages,
    int max_pages,
    int bm_words
) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t bm_off = static_cast<size_t>(kvh) * bm_words;
    int32_t* pt_head = d_page_table + static_cast<size_t>(kvh) * max_pages;
    int32_t* s2p     = lru.slot_to_page + static_cast<size_t>(kvh) * num_gpu_pages;

    for (int w = tid; w < bm_words; w += 128) {
        uint32_t free_w = lru.free_bm[bm_off + w];
        uint32_t ref_w  = lru.ref_bm[bm_off + w];
        const int s0 = w << 5;
        const int s_end = min(s0 + 32, num_gpu_pages);
        for (int s = s0; s < s_end; ++s) {
            const int p = s2p[s];
            if (p > last_kept_page) {
                if (p < max_pages) pt_head[p] = -1;
                s2p[s] = -1;
                const uint32_t bit = 1u << (s & 31);
                free_w |= bit;
                ref_w  &= ~bit;
            }
        }
        lru.free_bm[bm_off + w]  = free_w;
        lru.pin_bm[bm_off + w]   = 0u;
        lru.ref_bm[bm_off + w]   = ref_w;
        lru.dirty_bm[bm_off + w] = 0u;
    }
}

// 8-CTA (1 CTA / KV head) Zero-Roundtrip GPU Miss Collector + 1-Instruction `__ffs` Bitmask Clock-LRU Planner!
// Handles BOTH `m_count == 1` sorted decode (ZERO hash-table overhead!) AND `m_count > 1` / unsorted MTP & Prefill!
// Uses dynamic shared memory with Phase-A (`s_miss_ht[8192]`) / Phase-B (LRU bitmasks + `s_miss_slot[4096]`)
// temporal aliasing so even max `bm_words=1024` (131K cache) + `4096` misses/head uses <= 52 KiB smem on sm_120a!
template <bool FAST_1ROW_SORTED>
__global__ void __launch_bounds__(128) ink_shadow_gpu_plan_misses(
    const int* __restrict__ d_dsa_topk,       // [m_count, 8, k_far]
    const int* __restrict__ d_rpos,           // [total_rows] (nullable: nullptr => sparse)
    int32_t* __restrict__ d_page_table,       // [8, max_pages]
    ShadowHeadPage* __restrict__ d_pool,      // [8, num_gpu_pages]
    ShadowHeadPage* const* __restrict__ d_host_slabs,
    ShadowGpuLruState lru,
    ShadowPullOp* __restrict__ d_gpu_ops,
    int32_t* __restrict__ d_n_ops,
    unsigned long long* __restrict__ d_stats,
    int row_off,
    int m_count,
    int k_far,
    int max_pages,
    int num_gpu_pages,
    int bm_words,
    int ops_cap,
    int num_alloc_slabs,
    int admit_mode = 2,
    int max_promote_per_head = 384,
    bool skip_single_row_promote = false
) {
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ uint32_t smem[];
    uint32_t* s_hit_bm    = smem;                                                   // [bm_words]
    int32_t*  s_miss      = reinterpret_cast<int32_t*>(smem + bm_words);            // [kShadowMaxMissPerHead]
    uint32_t* s_tail      = smem + bm_words + kShadowMaxMissPerHead;
    // Phase A (!FAST_1ROW_SORTED only): open-addressing hash table [kShadowMissHtSize = 8192]
    // Stores packed `(pg << 8) | row_mask` (`0xFFFFFFFFu` = empty) for lock-free row-reuse admission!
    uint32_t* s_miss_ht   = s_tail;
    // Phase B (disjoint lifetime after Phase A __syncthreads()): LRU bitmasks + slot map
    uint32_t* s_free_bm   = s_tail;                                                 // [bm_words]
    uint32_t* s_pin_bm    = s_free_bm + bm_words;                                   // [bm_words]
    uint32_t* s_ref_bm    = s_pin_bm + bm_words;                                    // [bm_words]
    uint32_t* s_dirty_bm  = s_ref_bm + bm_words;                                    // [bm_words]
    int32_t*  s_miss_slot = reinterpret_cast<int32_t*>(s_dirty_bm + bm_words);      // [kShadowMaxMissPerHead]

    __shared__ int32_t s_base_op;
    __shared__ int32_t s_allocated;
    __shared__ int32_t s_n_miss;
    __shared__ int32_t s_n_admit;
    __shared__ int32_t s_n_hit;
    __shared__ int32_t s_extra_ovf;

    const size_t bm_off = static_cast<size_t>(kvh) * bm_words;
    for (int w = tid; w < bm_words; w += 128) {
        s_hit_bm[w] = 0u;
    }
    if constexpr (!FAST_1ROW_SORTED) {
        for (int i = tid; i < kShadowMissHtSize; i += 128) s_miss_ht[i] = 0xFFFFFFFFu;
    }
    if (tid == 0) {
        s_n_miss = 0;
        s_n_admit = 0;
        s_n_hit = 0;
        s_extra_ovf = 0;
    }
    __syncthreads();

    int32_t* pt_head = d_page_table + static_cast<size_t>(kvh) * max_pages;
    const int sparse_thresh = kShadowWSink + kShadowWLocal + k_far;

    if constexpr (FAST_1ROW_SORTED) {
        const bool active = (d_rpos == nullptr) || (d_rpos[row_off] >= sparse_thresh);
        if (active) {
            const int* tk = d_dsa_topk + static_cast<size_t>(kvh) * k_far;
            int local_hits = 0;
            for (int i = tid; i < k_far; i += 128) {
                const int kp = tk[i];
                if (kp < 0) continue;
                const int pg = kp >> kShadowPageShift;
                if (i > 0) {
                    const int prev_kp = tk[i - 1];
                    if (prev_kp >= 0 && (prev_kp >> kShadowPageShift) == pg) continue;
                }
                if (pg >= max_pages) continue;
                const int gp = pt_head[pg];
                if (gp >= 0) {
                    atomicOr(&s_hit_bm[gp >> 5], 1u << (gp & 31));
                    local_hits++;
                } else {
                    const int oi = atomicAdd(&s_n_miss, 1);
                    if (!skip_single_row_promote && oi < kShadowMaxMissPerHead) s_miss[oi] = pg;
                }
            }
            if (local_hits > 0) atomicAdd(&s_n_hit, local_hits);
        }
        __syncthreads();
        if (tid == 0) s_n_admit = skip_single_row_promote ? 0 : min(s_n_miss, kShadowMaxMissPerHead);
    } else {
        constexpr int kHtInsertCap = (kShadowMissHtSize * 3) / 4;  // 6144: keeps probe load factor <= 0.75
        const int total_toks = m_count * k_far;
        for (int idx = tid; idx < total_toks; idx += 128) {
            const int lrow = idx / k_far;
            const int i = idx - lrow * k_far;
            if (d_rpos != nullptr) {
                if (d_rpos[row_off + lrow] < sparse_thresh) continue;
            }
            const int* tk = d_dsa_topk + (static_cast<size_t>(lrow) * kShadowKvHeads + kvh) * k_far;
            const int kp = tk[i];
            if (kp < 0) continue;
            const int pg = kp >> kShadowPageShift;
            if (i > 0) {
                const int prev_kp = tk[i - 1];
                if (prev_kp >= 0 && (prev_kp >> kShadowPageShift) == pg) continue;
            }
            if (pg >= max_pages) continue;
            const int gp = pt_head[pg];
            if (gp >= 0) {
                const uint32_t mask = 1u << (gp & 31);
                const uint32_t old = atomicOr(&s_hit_bm[gp >> 5], mask);
                if ((old & mask) == 0u) atomicAdd(&s_n_hit, 1);
            } else {
                const uint32_t rbit = 1u << min(lrow, 7);
                const uint32_t key_hi = static_cast<uint32_t>(pg) << 8;
                uint32_t slot = (static_cast<uint32_t>(pg) * 2654435761u) & kShadowMissHtMask;
                bool done = false;
                for (int probe = 0; probe < kShadowMissHtSize; ++probe) {
                    const uint32_t cur = s_miss_ht[slot];
                    if ((cur & 0xFFFFFF00u) == key_hi) {
                        if ((cur & rbit) == 0u) atomicOr(&s_miss_ht[slot], rbit);
                        done = true;
                        break;
                    }
                    if (cur == 0xFFFFFFFFu) {
                        if (s_n_miss >= kHtInsertCap) {
                            break;
                        }
                        const uint32_t old = atomicCAS(&s_miss_ht[slot], 0xFFFFFFFFu, key_hi | rbit);
                        if (old == 0xFFFFFFFFu) {
                            atomicAdd(&s_n_miss, 1);
                            done = true;
                            break;
                        }
                        if ((old & 0xFFFFFF00u) == key_hi) {
                            if ((old & rbit) == 0u) atomicOr(&s_miss_ht[slot], rbit);
                            done = true;
                            break;
                        }
                    }
                    slot = (slot + 1u) & kShadowMissHtMask;
                }
                if (!done) atomicAdd(&s_extra_ovf, 1);
            }
        }
        __syncthreads();

        // Compact admitted cold pages into `s_miss[]` BEFORE Phase B aliases `s_miss_ht`.
        // Priority: multi-row shared pages (`popc(rmask) >= 2`) first!
        // Single-row speculative draft outliers bypass VRAM promotion -> direct 260 B L2-cached zero-copy read
        // (eliminating 8x 2080 B PCIe read-amp and hot-cache thrashing with 0 bit diffs!).
        const int eff_admit = (m_count >= 2) ? admit_mode : 0;
        const int cap_prom = (max_promote_per_head > 0)
            ? min(max_promote_per_head, kShadowMaxMissPerHead)
            : kShadowMaxMissPerHead;
        // Pass 1: always admit multi-row hits (`popc >= 2`) first so they never get crowded out by cap_prom!
        for (int s = tid; s < kShadowMissHtSize; s += 128) {
            const uint32_t ent = s_miss_ht[s];
            if (ent == 0xFFFFFFFFu) continue;
            const uint32_t rmask = ent & 0xFFu;
            if (__popc(rmask) >= 2) {
                const int oi = atomicAdd(&s_n_admit, 1);
                if (oi < cap_prom) s_miss[oi] = static_cast<int>(ent >> 8);
            }
        }
        __syncthreads();
        // Pass 2: if admit_mode < 2 and budget remains, admit anchor (mode 1) or all (mode 0) 1-row misses.
        if (eff_admit < 2 && s_n_admit < cap_prom) {
            for (int s = tid; s < kShadowMissHtSize; s += 128) {
                const uint32_t ent = s_miss_ht[s];
                if (ent == 0xFFFFFFFFu) continue;
                const uint32_t rmask = ent & 0xFFu;
                if (__popc(rmask) >= 2) continue;
                if (eff_admit == 1 && (rmask & 1u) == 0u) continue;
                const int oi = atomicAdd(&s_n_admit, 1);
                if (oi < cap_prom) s_miss[oi] = static_cast<int>(ent >> 8);
            }
        }
    }
    __syncthreads();

    const int raw_n_miss = s_n_miss;
    const int cap_limit = (max_promote_per_head > 0)
        ? min(max_promote_per_head, kShadowMaxMissPerHead)
        : kShadowMaxMissPerHead;
    const int nm = min(s_n_admit, cap_limit);
    const int dropped_misses = FAST_1ROW_SORTED
        ? (skip_single_row_promote ? 0 : max(0, raw_n_miss - kShadowMaxMissPerHead))
        : s_extra_ovf;
    if (nm == 0) {
        // 0 promotions needed (100% cache hit OR all misses were 1-row zero-copy outliers):
        // set ref bits for active hits in 1 vector op & exit!
        for (int w = tid; w < bm_words; w += 128) {
            if (s_hit_bm[w] != 0u) lru.ref_bm[bm_off + w] |= s_hit_bm[w];
        }
        if (tid == 0) {
            if (s_n_hit > 0) atomicAdd(&d_stats[0], static_cast<unsigned long long>(s_n_hit));
            if (raw_n_miss + s_extra_ovf > 0) {
                atomicAdd(&d_stats[1], static_cast<unsigned long long>(raw_n_miss + s_extra_ovf));
            }
            if (dropped_misses > 0) {
                atomicAdd(&d_stats[3], static_cast<unsigned long long>(dropped_misses));
            }
        }
        return;
    }

    // Phase B: `s_miss_ht` is now dead -> load LRU bitmasks into overlaid shared memory in parallel!
    for (int w = tid; w < bm_words; w += 128) {
        s_free_bm[w]  = lru.free_bm[bm_off + w];
        s_pin_bm[w]   = lru.pin_bm[bm_off + w];
        s_ref_bm[w]   = lru.ref_bm[bm_off + w] | s_hit_bm[w];
        s_dirty_bm[w] = lru.dirty_bm[bm_off + w];
    }
    __syncthreads();

    if (tid == 0) {
        int hand = lru.clock_hand[kvh];
        int free_hint = 0;
        int evicts = 0;
        int overflows = dropped_misses;
        int allocated = 0;

        // 100% shared-memory-only slot selection (ZERO global loads/stores, ZERO modulo!)
        for (int i = 0; i < nm; ++i) {
            const int pg = s_miss[i];
            if (d_host_slabs[pg >> kShadowSlabPageShift] == nullptr) {
                continue;
            }
            const int s = shadow_pick_slot_bm(
                s_free_bm, s_pin_bm, s_ref_bm, s_dirty_bm, s_hit_bm,
                hand, free_hint, num_gpu_pages, bm_words, evicts);
            if (s < 0) {
                overflows += (nm - i);
                break;
            } else {
                s_miss[allocated] = pg;
                s_miss_slot[allocated] = s;
                allocated++;
            }
        }
        int base_op = 0;
        if (allocated > 0) {
            base_op = atomicAdd(d_n_ops, allocated);
            if (base_op >= ops_cap) {
                for (int i = 0; i < allocated; ++i) {
                    const int s = s_miss_slot[i];
                    s_free_bm[s >> 5] |= (1u << (s & 31));
                }
                overflows += allocated;
                allocated = 0;
            } else if (base_op + allocated > ops_cap) {
                const int keep = ops_cap - base_op;
                for (int i = keep; i < allocated; ++i) {
                    const int s = s_miss_slot[i];
                    s_free_bm[s >> 5] |= (1u << (s & 31));
                }
                overflows += (allocated - keep);
                allocated = keep;
            }
        }
        s_base_op = base_op;
        s_allocated = allocated;
        lru.clock_hand[kvh] = hand;
        if (s_n_hit > 0)   atomicAdd(&d_stats[0], static_cast<unsigned long long>(s_n_hit));
        atomicAdd(&d_stats[1], static_cast<unsigned long long>(raw_n_miss + s_extra_ovf));
        if (evicts > 0)    atomicAdd(&d_stats[2], static_cast<unsigned long long>(evicts));
        if (overflows > 0) atomicAdd(&d_stats[3], static_cast<unsigned long long>(overflows));
        if (allocated > 0) atomicAdd(&d_stats[4], static_cast<unsigned long long>(allocated));
    }
    __syncthreads();

    // All 128 threads update s2p, d_page_table (old_p=-1 & pg=s, 100% disjoint!), and d_gpu_ops IN PARALLEL!
    const int base_op = s_base_op;
    const int allocated = s_allocated;
    int32_t* s2p = lru.slot_to_page + static_cast<size_t>(kvh) * num_gpu_pages;
    ShadowHeadPage* pool_head = d_pool + static_cast<size_t>(kvh) * num_gpu_pages;
    for (int i = tid; i < allocated; i += 128) {
        const int pg = s_miss[i];
        const int s  = s_miss_slot[i];
        const int old_p = s2p[s];
        if (old_p >= 0) pt_head[old_p] = -1;
        pt_head[pg] = s;
        s2p[s] = pg;
        ShadowPullOp op;
        op.src = d_host_slabs[pg >> kShadowSlabPageShift] +
                 static_cast<size_t>(kvh) * kShadowSlabPages + (pg & kShadowSlabPageMask);
        op.dst = pool_head + s;
        d_gpu_ops[base_op + i] = op;
    }

    for (int w = tid; w < bm_words; w += 128) {
        lru.free_bm[bm_off + w] = s_free_bm[w];
        lru.ref_bm[bm_off + w]  = s_ref_bm[w];
    }
}

// 384-CTA Blackwell PCIe5 Zero-Copy Pull Kernel with QKPV last-CTA `*d_n_ops = 0` auto-reset!
// Exits in ~0.5 us when `*d_n_ops == 0`, saturates ~45 GB/s PCIe5 when misses > 0 (0 idle-CTA atomic contention!).
__global__ void __launch_bounds__(128) ink_shadow_gpu_pull_dynamic(
    const ShadowPullOp* __restrict__ d_gpu_ops,
    int32_t* __restrict__ d_n_ops,
    unsigned int* __restrict__ d_done_count
) {
    const int n_ops = __ldcg(d_n_ops);
    if (n_ops <= 0) return;
    const int active_blks = min(n_ops, static_cast<int>(gridDim.x));
    if (static_cast<int>(blockIdx.x) >= active_blks) return;

    for (int idx = static_cast<int>(blockIdx.x); idx < n_ops; idx += active_blks) {
        const ShadowPullOp op = d_gpu_ops[idx];
        const uint4* __restrict__ s = reinterpret_cast<const uint4*>(op.src);
        uint4* __restrict__ d = reinterpret_cast<uint4*>(op.dst);
        for (int i = threadIdx.x; i < kShadowHeadPageUint4s; i += 128) {
            d[i] = s[i];
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int done = atomicAdd(d_done_count, 1u) + 1u;
        if (done == static_cast<unsigned int>(active_blks)) {
            *d_done_count = 0u;
            *d_n_ops = 0;
        }
    }
}

// Diagnostic 1-CTA GPU Miss Collector writing `[n_miss, miss_pages[]]` to host-mapped pinned memory
// (zero-sleep spin handoff with `st.release.sys.global.u64`, just like `gpu_route`!).
__global__ void __launch_bounds__(256) ink_shadow_collect_misses(
    const int* __restrict__ d_dsa_topk,
    const int* __restrict__ d_rpos,
    const int32_t* __restrict__ d_page_table,
    MappedShadowPacket* __restrict__ pkt,
    int row_off,
    int k_far,
    int max_pages,
    uint64_t seq
) {
    const int kvh  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    __shared__ int32_t s_miss[kShadowKvHeads][256];

    const bool active = (d_rpos == nullptr) || (d_rpos[row_off] >= kShadowWSink + kShadowWLocal + k_far);
    int n_miss = 0, n_hit = 0;
    if (active) {
        const int* tk = d_dsa_topk + static_cast<size_t>(kvh) * k_far;
        const int32_t* pt_head = d_page_table + static_cast<size_t>(kvh) * max_pages;
        int prev_tail_pg = -1;
        for (int base = 0; base < k_far; base += 32) {
            const int i = base + lane;
            const int kp = (i < k_far) ? tk[i] : -1;
            const int pg = (kp >= 0) ? (kp >> kShadowPageShift) : -1;
            int prev_pg = __shfl_up_sync(0xffffffffu, pg, 1);
            if (lane == 0) prev_pg = prev_tail_pg;
            prev_tail_pg = __shfl_sync(0xffffffffu, pg, 31);
            const bool is_new = (pg >= 0) && (pg != prev_pg) && (pg < max_pages);
            const int gp = is_new ? pt_head[pg] : -2;
            const bool is_miss = is_new && (gp < 0);
            const bool is_hit  = is_new && (gp >= 0);
            const uint32_t miss_bm = __ballot_sync(0xffffffffu, is_miss);
            if (miss_bm != 0u) {
                const int off = __popc(miss_bm & lane_mask_lt);
                if (is_miss) {
                    const int dst_i = n_miss + off;
                    if (dst_i < 256) s_miss[kvh][dst_i] = pg;
                    else if (dst_i < kShadowMaxMissPerHead) pkt->miss_pages[kvh][dst_i] = pg;
                }
                n_miss += __popc(miss_bm);
            }
            n_hit += __popc(__ballot_sync(0xffffffffu, is_hit));
        }
    }
    __syncwarp();
    const int nm = min(n_miss, kShadowMaxMissPerHead);
    const int nbuf = min(nm, 256);
    for (int i = lane; i < nbuf; i += 32) pkt->miss_pages[kvh][i] = s_miss[kvh][i];
    if (lane == 0) {
        pkt->n_miss[kvh] = nm;
        pkt->n_hit[kvh]  = n_hit;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&pkt->ready_seq), "l"(seq) : "memory");
    }
}

#endif  // __CUDACC__

class ShadowKvManager {
public:
    bool initialized   = false;
    int  num_layers    = kShadowNumGlobalLayers;
    int  cache_tokens  = kShadowDefaultCacheTokens;
    int  num_gpu_pages = kShadowDefaultCacheTokens / kShadowPageSize;
    int  bm_words      = (kShadowDefaultCacheTokens / kShadowPageSize + 31) / 32;
    int  max_pages     = 0;
    int  max_slabs     = 0;
    int  ops_cap       = 0;

    // Dedicated non-blocking stream for PCIe5 ShadowKV page pulls (never queues behind MoE H2D waves on copy_stream!)
    cudaStream_t pull_stream = nullptr;

    // Per-layer GPU Hot KV Pool + Page Table + Slab Pointer Table + Bitmask Clock-LRU State
    ShadowHeadPage*     d_pool[kShadowNumGlobalLayers]       = {};
    int32_t*            d_page_table[kShadowNumGlobalLayers] = {};
    ShadowHeadPage**    d_host_slabs[kShadowNumGlobalLayers] = {};
    ShadowGpuLruState   d_lru[kShadowNumGlobalLayers]        = {};
    ShadowPullOp*       d_gpu_ops[kShadowNumGlobalLayers]    = {};
    int32_t*            d_n_ops[kShadowNumGlobalLayers]      = {};
    unsigned int*       d_done_count[kShadowNumGlobalLayers] = {};
    unsigned long long* d_stats                              = nullptr;

    // Per-layer Lazy Host Pinned+Mapped Cold KV Slabs
    std::vector<ShadowHeadPage*> host_slabs_h[kShadowNumGlobalLayers];
    std::vector<ShadowHeadPage*> host_slabs_d[kShadowNumGlobalLayers];
    std::vector<uint8_t>         host_slabs_mmap[kShadowNumGlobalLayers];

    // Optional mapped host packet for diagnostic `collect_misses_to_host()`
    MappedShadowPacket* h_pkt[kShadowNumGlobalLayers] = {};
    MappedShadowPacket* d_pkt[kShadowNumGlobalLayers] = {};
    uint64_t            pkt_seq[kShadowNumGlobalLayers] = {};

    // Per-layer CUDA Events & Synchronization State
    cudaEvent_t shadow_write_ev[kShadowNumGlobalLayers] = {};
    cudaEvent_t shadow_d2h_ev[kShadowNumGlobalLayers]   = {};
    cudaEvent_t shadow_plan_ev[kShadowNumGlobalLayers]  = {};
    cudaEvent_t shadow_ready_ev[kShadowNumGlobalLayers] = {};
    bool        d2h_pending[kShadowNumGlobalLayers]     = {};
    bool        d2h_all_pinned[kShadowNumGlobalLayers]  = {};
    bool        pull_pending[kShadowNumGlobalLayers]    = {};

    // Per-layer Host Window Bookkeeping
    int  pinned_loc_lo[kShadowNumGlobalLayers]           = {};
    int  pinned_loc_hi[kShadowNumGlobalLayers]           = {};
    int  max_written_page[kShadowNumGlobalLayers]        = {};
    bool tail_page_dirty[kShadowNumGlobalLayers]         = {};
    bool all_resident_contiguous[kShadowNumGlobalLayers] = {};

    inline bool is_all_resident(int g) const {
        return initialized && g >= 0 && g < num_layers && all_resident_contiguous[g];
    }

    // Runtime Statistics (synced from `d_stats` on demand via `sync_stats()`)
    int admit_mode = 2;              // 0=promote all, 1=anchor-or-2hit, 2=2hit-only on m_count>=2 MTP steps!
    int max_promote_per_head = 384;  // cap serial Clock-LRU promotions/head/step (0=uncapped)
    uint64_t stat_hits           = 0;
    uint64_t stat_misses         = 0;
    uint64_t stat_evictions      = 0;
    uint64_t stat_overflow_pages = 0;
    uint64_t stat_h2d_bytes      = 0;
    uint64_t stat_slab_h2d_bytes = 0;
    uint64_t stat_d2h_bytes      = 0;
    uint64_t stat_slabs_alloced  = 0;
    uint64_t stat_slabs_freed    = 0;

    static inline int align_cache_tokens(int req_tokens) {
        int t = std::max(kShadowMinCacheTokens, std::min(kShadowMaxCacheTokens, req_tokens));
        return ((t + kShadowPageSize - 1) / kShadowPageSize) * kShadowPageSize;
    }

    static inline size_t slab_bytes_per_layer() {
        return static_cast<size_t>(kShadowKvHeads) * kShadowSlabPages * sizeof(ShadowHeadPage);
    }

    static inline size_t estimate_vram_bytes(int ring_cap, int req_cache_tokens, int n_layers = kShadowNumGlobalLayers) {
        const int ctoks = align_cache_tokens(req_cache_tokens);
        const int ngp = ctoks / kShadowPageSize;
        const int bmw = (ngp + 31) / 32;
        const int aligned_ring = ((std::max(64, ring_cap) + 63) / 64) * 64;
        const int mp = (aligned_ring + kShadowPageSize - 1) / kShadowPageSize;
        const int ms = std::max(1, (mp + kShadowSlabPages - 1) / kShadowSlabPages);
        const int ocap = kShadowKvHeads * kShadowMaxMissPerHead;
        const size_t per_layer =
            static_cast<size_t>(kShadowKvHeads) * ngp * sizeof(ShadowHeadPage) +
            static_cast<size_t>(kShadowKvHeads) * mp * sizeof(int32_t) +
            static_cast<size_t>(ms) * sizeof(ShadowHeadPage*) +
            static_cast<size_t>(kShadowKvHeads) * ngp * sizeof(int32_t) +
            4ull * static_cast<size_t>(kShadowKvHeads) * bmw * sizeof(uint32_t) +
            static_cast<size_t>(kShadowKvHeads) * sizeof(int32_t) +
            static_cast<size_t>(ocap) * sizeof(ShadowPullOp) +
            sizeof(int32_t) + sizeof(unsigned int);
        return static_cast<size_t>(n_layers) * per_layer + kShadowStatCount * sizeof(unsigned long long);
    }

    size_t vram_bytes() const {
        if (!initialized) return 0;
        return estimate_vram_bytes(max_pages * kShadowPageSize, cache_tokens, num_layers);
    }

    size_t total_host_slab_bytes() const {
        size_t tot = 0;
        for (int g = 0; g < num_layers; ++g) tot += host_slabs_h[g].size() * slab_bytes_per_layer();
        return tot;
    }

    size_t total_host_slabs() const {
        size_t tot = 0;
        for (int g = 0; g < num_layers; ++g) tot += host_slabs_h[g].size();
        return tot;
    }

    ~ShadowKvManager() {
        free_all();
    }

    // O(1) pointer/handle swap between Bank 0 and Bank 1 (caller must sync compute/d2h/pull streams first!)
    void swap(ShadowKvManager& o) noexcept {
        std::swap(initialized, o.initialized);
        std::swap(num_layers, o.num_layers);
        std::swap(cache_tokens, o.cache_tokens);
        std::swap(num_gpu_pages, o.num_gpu_pages);
        std::swap(bm_words, o.bm_words);
        std::swap(max_pages, o.max_pages);
        std::swap(max_slabs, o.max_slabs);
        std::swap(ops_cap, o.ops_cap);
        std::swap(pull_stream, o.pull_stream);
        std::swap(d_stats, o.d_stats);
        for (int g = 0; g < kShadowNumGlobalLayers; ++g) {
            std::swap(d_pool[g], o.d_pool[g]);
            std::swap(d_page_table[g], o.d_page_table[g]);
            std::swap(d_host_slabs[g], o.d_host_slabs[g]);
            std::swap(d_lru[g], o.d_lru[g]);
            std::swap(d_gpu_ops[g], o.d_gpu_ops[g]);
            std::swap(d_n_ops[g], o.d_n_ops[g]);
            std::swap(d_done_count[g], o.d_done_count[g]);
            host_slabs_h[g].swap(o.host_slabs_h[g]);
            host_slabs_d[g].swap(o.host_slabs_d[g]);
            host_slabs_mmap[g].swap(o.host_slabs_mmap[g]);
            std::swap(h_pkt[g], o.h_pkt[g]);
            std::swap(d_pkt[g], o.d_pkt[g]);
            std::swap(pkt_seq[g], o.pkt_seq[g]);
            std::swap(shadow_write_ev[g], o.shadow_write_ev[g]);
            std::swap(shadow_d2h_ev[g], o.shadow_d2h_ev[g]);
            std::swap(shadow_plan_ev[g], o.shadow_plan_ev[g]);
            std::swap(shadow_ready_ev[g], o.shadow_ready_ev[g]);
            std::swap(d2h_pending[g], o.d2h_pending[g]);
            std::swap(d2h_all_pinned[g], o.d2h_all_pinned[g]);
            std::swap(pull_pending[g], o.pull_pending[g]);
            std::swap(pinned_loc_lo[g], o.pinned_loc_lo[g]);
            std::swap(pinned_loc_hi[g], o.pinned_loc_hi[g]);
            std::swap(max_written_page[g], o.max_written_page[g]);
            std::swap(tail_page_dirty[g], o.tail_page_dirty[g]);
            std::swap(all_resident_contiguous[g], o.all_resident_contiguous[g]);
        }
        std::swap(admit_mode, o.admit_mode);
        std::swap(max_promote_per_head, o.max_promote_per_head);
        std::swap(stat_hits, o.stat_hits);
        std::swap(stat_misses, o.stat_misses);
        std::swap(stat_evictions, o.stat_evictions);
        std::swap(stat_overflow_pages, o.stat_overflow_pages);
        std::swap(stat_h2d_bytes, o.stat_h2d_bytes);
        std::swap(stat_slab_h2d_bytes, o.stat_slab_h2d_bytes);
        std::swap(stat_d2h_bytes, o.stat_d2h_bytes);
        std::swap(stat_slabs_alloced, o.stat_slabs_alloced);
        std::swap(stat_slabs_freed, o.stat_slabs_freed);
    }

    static inline void cuda_check(cudaError_t err, const char* file, int line) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("ShadowKV CUDA error at ") + file + ":" +
                                     std::to_string(line) + ": " + cudaGetErrorString(err));
        }
    }

    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    void init_lru_device_state(int g, cudaStream_t st = nullptr) {
        const size_t s2p_bytes = static_cast<size_t>(kShadowKvHeads) * num_gpu_pages * sizeof(int32_t);
        const size_t bm_bytes  = static_cast<size_t>(kShadowKvHeads) * bm_words * sizeof(uint32_t);
        cuda_check(cudaMemsetAsync(d_lru[g].slot_to_page, 0xFF, s2p_bytes, st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_lru[g].free_bm, 0xFF, bm_bytes, st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_lru[g].pin_bm, 0, bm_bytes, st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_lru[g].ref_bm, 0, bm_bytes, st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_lru[g].dirty_bm, 0, bm_bytes, st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_lru[g].clock_hand, 0, kShadowKvHeads * sizeof(int32_t), st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_n_ops[g], 0, sizeof(int32_t), st), __FILE__, __LINE__);
        cuda_check(cudaMemsetAsync(d_done_count[g], 0, sizeof(unsigned int), st), __FILE__, __LINE__);
    }

    void init(int ring_cap, int req_cache_tokens, int n_layers = kShadowNumGlobalLayers) {
        free_all();
        num_layers = std::max(1, std::min(n_layers, kShadowNumGlobalLayers));
        cache_tokens = align_cache_tokens(req_cache_tokens);
        num_gpu_pages = cache_tokens / kShadowPageSize;
        bm_words = (num_gpu_pages + 31) / 32;
        const int aligned_ring = ((std::max(64, ring_cap) + 63) / 64) * 64;
        max_pages = (aligned_ring + kShadowPageSize - 1) / kShadowPageSize;
        max_slabs = std::max(1, (max_pages + kShadowSlabPages - 1) / kShadowSlabPages);
        ops_cap = kShadowKvHeads * kShadowMaxMissPerHead;

        cuda_check(cudaStreamCreateWithFlags(&pull_stream, cudaStreamNonBlocking), __FILE__, __LINE__);

        const size_t pool_bytes = static_cast<size_t>(kShadowKvHeads) * num_gpu_pages * sizeof(ShadowHeadPage);
        const size_t pt_bytes   = static_cast<size_t>(kShadowKvHeads) * max_pages * sizeof(int32_t);
        const size_t sl_bytes   = static_cast<size_t>(max_slabs) * sizeof(ShadowHeadPage*);
        const size_t s2p_bytes  = static_cast<size_t>(kShadowKvHeads) * num_gpu_pages * sizeof(int32_t);
        const size_t bm_bytes   = static_cast<size_t>(kShadowKvHeads) * bm_words * sizeof(uint32_t);
        const size_t op_bytes   = static_cast<size_t>(ops_cap) * sizeof(ShadowPullOp);

        cuda_check(cudaMalloc(&d_stats, kShadowStatCount * sizeof(unsigned long long)), __FILE__, __LINE__);
        cuda_check(cudaMemset(d_stats, 0, kShadowStatCount * sizeof(unsigned long long)), __FILE__, __LINE__);

        for (int g = 0; g < num_layers; ++g) {
            cuda_check(cudaMalloc(&d_pool[g], pool_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_page_table[g], pt_bytes), __FILE__, __LINE__);
            cuda_check(cudaMemset(d_page_table[g], 0xFF, pt_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_host_slabs[g], sl_bytes), __FILE__, __LINE__);
            cuda_check(cudaMemset(d_host_slabs[g], 0, sl_bytes), __FILE__, __LINE__);

            cuda_check(cudaMalloc(&d_lru[g].slot_to_page, s2p_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_lru[g].free_bm, bm_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_lru[g].pin_bm, bm_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_lru[g].ref_bm, bm_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_lru[g].dirty_bm, bm_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_lru[g].clock_hand, kShadowKvHeads * sizeof(int32_t)), __FILE__, __LINE__);

            cuda_check(cudaMalloc(&d_gpu_ops[g], op_bytes), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_n_ops[g], sizeof(int32_t)), __FILE__, __LINE__);
            cuda_check(cudaMalloc(&d_done_count[g], sizeof(unsigned int)), __FILE__, __LINE__);
            init_lru_device_state(g, nullptr);

            cuda_check(cudaHostAlloc(&h_pkt[g], sizeof(MappedShadowPacket), cudaHostAllocMapped), __FILE__, __LINE__);
            std::memset(h_pkt[g], 0, sizeof(MappedShadowPacket));
            cuda_check(cudaHostGetDevicePointer(&d_pkt[g], h_pkt[g], 0), __FILE__, __LINE__);

            cuda_check(cudaEventCreateWithFlags(&shadow_write_ev[g], cudaEventDisableTiming), __FILE__, __LINE__);
            cuda_check(cudaEventCreateWithFlags(&shadow_d2h_ev[g], cudaEventDisableTiming), __FILE__, __LINE__);
            cuda_check(cudaEventCreateWithFlags(&shadow_plan_ev[g], cudaEventDisableTiming), __FILE__, __LINE__);
            cuda_check(cudaEventCreateWithFlags(&shadow_ready_ev[g], cudaEventDisableTiming), __FILE__, __LINE__);

            d2h_pending[g] = false;
            d2h_all_pinned[g] = false;
            pull_pending[g] = false;
            pinned_loc_lo[g] = 0;
            pinned_loc_hi[g] = -1;
            max_written_page[g] = -1;
            tail_page_dirty[g] = false;
            all_resident_contiguous[g] = true;
            pkt_seq[g] = 0;
        }
        cuda_check(cudaDeviceSynchronize(), __FILE__, __LINE__);
#ifdef __CUDACC__
        {
            static size_t s_max_smem_fast = 45056;
            static size_t s_max_smem_multi = 45056;
            const size_t smem_fast = plan_misses_smem_bytes(bm_words, true);
            const size_t smem_multi = plan_misses_smem_bytes(bm_words, false);
            if (smem_fast > s_max_smem_fast) {
                cuda_check(cudaFuncSetAttribute(
                    ink_shadow_gpu_plan_misses<true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(smem_fast)), __FILE__, __LINE__);
                s_max_smem_fast = smem_fast;
            }
            if (smem_multi > s_max_smem_multi) {
                cuda_check(cudaFuncSetAttribute(
                    ink_shadow_gpu_plan_misses<false>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(smem_multi)), __FILE__, __LINE__);
                s_max_smem_multi = smem_multi;
            }
        }
#endif
        initialized = true;
    }

    void sync_stats(cudaStream_t st = nullptr) {
        if (!initialized || !d_stats) return;
        unsigned long long h_st[kShadowStatCount] = {};
        if (st) cuda_check(cudaStreamSynchronize(st), __FILE__, __LINE__);
        cuda_check(cudaMemcpy(h_st, d_stats, sizeof(h_st), cudaMemcpyDeviceToHost), __FILE__, __LINE__);
        stat_hits           = static_cast<uint64_t>(h_st[0]);
        stat_misses         = static_cast<uint64_t>(h_st[1]);
        stat_evictions      = static_cast<uint64_t>(h_st[2]);
        stat_overflow_pages = static_cast<uint64_t>(h_st[3]);
        stat_h2d_bytes      = static_cast<uint64_t>(h_st[4]) * sizeof(ShadowHeadPage);
    }

    static inline void free_mapped_slab(ShadowHeadPage* p, size_t sb, uint8_t is_mmap) {
        if (!p) return;
#ifdef __linux__
        if (is_mmap) {
            const size_t map_bytes = (sb + 4095ull) & ~4095ull;
            cudaHostUnregister(p);
            munmap(p, map_bytes);
            return;
        }
#endif
        (void)sb;
        (void)is_mmap;
        cudaFreeHost(p);
    }

    static inline void alloc_mapped_slab(size_t sb, ShadowHeadPage*& h_ptr, ShadowHeadPage*& d_ptr, uint8_t& is_mmap) {
        h_ptr = nullptr;
        d_ptr = nullptr;
        is_mmap = 0;
#ifdef __linux__
        const size_t map_bytes = (sb + 4095ull) & ~4095ull;
        void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            volatile char* cp = static_cast<volatile char*>(p);
            for (size_t off = 0; off < map_bytes; off += 4096ull) cp[off] = 0;
            if (cudaHostRegister(p, map_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                cuda_check(cudaHostGetDevicePointer(&d_ptr, p, 0), __FILE__, __LINE__);
                h_ptr = static_cast<ShadowHeadPage*>(p);
                is_mmap = 1;
                return;
            }
            munmap(p, map_bytes);
        }
#endif
        cuda_check(cudaHostAlloc(&h_ptr, sb, cudaHostAllocMapped), __FILE__, __LINE__);
        cuda_check(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0), __FILE__, __LINE__);
    }

    void free_host_slabs_above(int keep_slabs) {
        const int keep = std::max(0, keep_slabs);
        const size_t sb = slab_bytes_per_layer();
        for (int g = 0; g < num_layers; ++g) {
            while (static_cast<int>(host_slabs_h[g].size()) > keep) {
                ShadowHeadPage* p = host_slabs_h[g].back();
                const uint8_t is_mm = host_slabs_mmap[g].empty() ? 0u : host_slabs_mmap[g].back();
                host_slabs_h[g].pop_back();
                host_slabs_d[g].pop_back();
                if (!host_slabs_mmap[g].empty()) host_slabs_mmap[g].pop_back();
                if (p) {
                    free_mapped_slab(p, sb, is_mm);
                    stat_slabs_freed++;
                }
            }
            if (d_host_slabs[g] && max_slabs > keep) {
                const size_t clr = static_cast<size_t>(max_slabs - keep) * sizeof(ShadowHeadPage*);
                cudaMemset(d_host_slabs[g] + keep, 0, clr);
            }
        }
    }

    void free_all() {
        if (initialized) {
            for (int g = 0; g < num_layers; ++g) {
                if (d2h_pending[g] && shadow_d2h_ev[g]) cudaEventSynchronize(shadow_d2h_ev[g]);
                if (pull_pending[g] && shadow_ready_ev[g]) cudaEventSynchronize(shadow_ready_ev[g]);
            }
        }
        if (pull_stream) {
            cudaStreamSynchronize(pull_stream);
            cudaStreamDestroy(pull_stream);
            pull_stream = nullptr;
        }
        if (d_stats) { cudaFree(d_stats); d_stats = nullptr; }
        const size_t sb = slab_bytes_per_layer();
        for (int g = 0; g < kShadowNumGlobalLayers; ++g) {
            for (size_t i = 0; i < host_slabs_h[g].size(); ++i) {
                ShadowHeadPage* p = host_slabs_h[g][i];
                const uint8_t is_mm = (i < host_slabs_mmap[g].size()) ? host_slabs_mmap[g][i] : 0u;
                if (p) {
                    free_mapped_slab(p, sb, is_mm);
                    stat_slabs_freed++;
                }
            }
            host_slabs_h[g].clear();
            host_slabs_d[g].clear();
            host_slabs_mmap[g].clear();
            if (d_pool[g]) { cudaFree(d_pool[g]); d_pool[g] = nullptr; }
            if (d_page_table[g]) { cudaFree(d_page_table[g]); d_page_table[g] = nullptr; }
            if (d_host_slabs[g]) { cudaFree(d_host_slabs[g]); d_host_slabs[g] = nullptr; }
            if (d_lru[g].slot_to_page) { cudaFree(d_lru[g].slot_to_page); d_lru[g].slot_to_page = nullptr; }
            if (d_lru[g].free_bm)      { cudaFree(d_lru[g].free_bm);      d_lru[g].free_bm = nullptr; }
            if (d_lru[g].pin_bm)       { cudaFree(d_lru[g].pin_bm);       d_lru[g].pin_bm = nullptr; }
            if (d_lru[g].ref_bm)       { cudaFree(d_lru[g].ref_bm);       d_lru[g].ref_bm = nullptr; }
            if (d_lru[g].dirty_bm)     { cudaFree(d_lru[g].dirty_bm);     d_lru[g].dirty_bm = nullptr; }
            if (d_lru[g].clock_hand)   { cudaFree(d_lru[g].clock_hand);   d_lru[g].clock_hand = nullptr; }
            if (d_gpu_ops[g])          { cudaFree(d_gpu_ops[g]);          d_gpu_ops[g] = nullptr; }
            if (d_n_ops[g])            { cudaFree(d_n_ops[g]);            d_n_ops[g] = nullptr; }
            if (d_done_count[g])       { cudaFree(d_done_count[g]);       d_done_count[g] = nullptr; }
            if (h_pkt[g]) { cudaFreeHost(h_pkt[g]); h_pkt[g] = nullptr; d_pkt[g] = nullptr; }
            if (shadow_write_ev[g]) { cudaEventDestroy(shadow_write_ev[g]); shadow_write_ev[g] = nullptr; }
            if (shadow_d2h_ev[g])   { cudaEventDestroy(shadow_d2h_ev[g]);   shadow_d2h_ev[g] = nullptr; }
            if (shadow_plan_ev[g])  { cudaEventDestroy(shadow_plan_ev[g]);  shadow_plan_ev[g] = nullptr; }
            if (shadow_ready_ev[g]) { cudaEventDestroy(shadow_ready_ev[g]); shadow_ready_ev[g] = nullptr; }
            d2h_pending[g] = false;
            d2h_all_pinned[g] = false;
            pull_pending[g] = false;
            pinned_loc_lo[g] = 0;
            pinned_loc_hi[g] = -1;
            max_written_page[g] = -1;
            tail_page_dirty[g] = false;
            all_resident_contiguous[g] = true;
            pkt_seq[g] = 0;
        }
        max_pages = 0;
        max_slabs = 0;
        ops_cap = 0;
        initialized = false;
    }

    // Reset page tables & LRU state; optionally free lazy host slabs beyond `keep_tokens`
    // (pass keep_tokens < 0 to preserve existing host slabs in-place; 0 to free ALL host slabs!).
    void reset(int keep_tokens = 0, cudaStream_t st = nullptr) {
        if (!initialized) return;
        for (int g = 0; g < num_layers; ++g) {
            if (d2h_pending[g] && shadow_d2h_ev[g]) {
                cuda_check(cudaEventSynchronize(shadow_d2h_ev[g]), __FILE__, __LINE__);
                d2h_pending[g] = false;
                d2h_all_pinned[g] = false;
            }
            if (pull_pending[g] && shadow_ready_ev[g]) {
                cuda_check(cudaEventSynchronize(shadow_ready_ev[g]), __FILE__, __LINE__);
                pull_pending[g] = false;
            }
            const size_t pt_bytes = static_cast<size_t>(kShadowKvHeads) * max_pages * sizeof(int32_t);
            cuda_check(cudaMemsetAsync(d_page_table[g], 0xFF, pt_bytes, st), __FILE__, __LINE__);
            init_lru_device_state(g, st);
            pinned_loc_lo[g] = 0;
            pinned_loc_hi[g] = -1;
            max_written_page[g] = -1;
            tail_page_dirty[g] = false;
            all_resident_contiguous[g] = true;
        }
        cuda_check(cudaStreamSynchronize(st), __FILE__, __LINE__);
        if (keep_tokens >= 0) {
            const int keep_slabs = (keep_tokens > 0) ? ((keep_tokens + kShadowSlabTokens - 1) / kShadowSlabTokens) : 0;
            free_host_slabs_above(keep_slabs);
        }
    }

    // Grow `d_page_table[g]` and `d_host_slabs[g]` cleanly when `global_ring` expands (preserves ALL mappings & slabs!).
    void grow_max_pages(int new_ring, cudaStream_t st) {
        if (!initialized) return;
        const int aligned_ring = ((std::max(64, new_ring) + 63) / 64) * 64;
        const int new_max_pages = (aligned_ring + kShadowPageSize - 1) / kShadowPageSize;
        if (new_max_pages <= max_pages) return;
        const int new_max_slabs = std::max(1, (new_max_pages + kShadowSlabPages - 1) / kShadowSlabPages);
        const int old_pages = max_pages;

        for (int g = 0; g < num_layers; ++g) {
            if (d2h_pending[g]) {
                cuda_check(cudaEventSynchronize(shadow_d2h_ev[g]), __FILE__, __LINE__);
                d2h_pending[g] = false;
                d2h_all_pinned[g] = false;
            }
            if (pull_pending[g]) {
                cuda_check(cudaEventSynchronize(shadow_ready_ev[g]), __FILE__, __LINE__);
                pull_pending[g] = false;
            }
            int32_t* new_pt = nullptr;
            const size_t new_pt_bytes = static_cast<size_t>(kShadowKvHeads) * new_max_pages * sizeof(int32_t);
            cuda_check(cudaMalloc(&new_pt, new_pt_bytes), __FILE__, __LINE__);
            cuda_check(cudaMemsetAsync(new_pt, 0xFF, new_pt_bytes, st), __FILE__, __LINE__);
            const size_t spitch = static_cast<size_t>(old_pages) * sizeof(int32_t);
            const size_t dpitch = static_cast<size_t>(new_max_pages) * sizeof(int32_t);
            cuda_check(cudaMemcpy2DAsync(new_pt, dpitch, d_page_table[g], spitch, spitch,
                                         kShadowKvHeads, cudaMemcpyDeviceToDevice, st), __FILE__, __LINE__);
            cuda_check(cudaStreamSynchronize(st), __FILE__, __LINE__);
            cuda_check(cudaFree(d_page_table[g]), __FILE__, __LINE__);
            d_page_table[g] = new_pt;

            if (new_max_slabs > max_slabs) {
                ShadowHeadPage** new_sl = nullptr;
                const size_t new_sl_bytes = static_cast<size_t>(new_max_slabs) * sizeof(ShadowHeadPage*);
                cuda_check(cudaMalloc(&new_sl, new_sl_bytes), __FILE__, __LINE__);
                cuda_check(cudaMemset(new_sl, 0, new_sl_bytes), __FILE__, __LINE__);
                if (!host_slabs_d[g].empty()) {
                    cuda_check(cudaMemcpy(new_sl, host_slabs_d[g].data(),
                                          host_slabs_d[g].size() * sizeof(ShadowHeadPage*),
                                          cudaMemcpyHostToDevice), __FILE__, __LINE__);
                }
                cuda_check(cudaFree(d_host_slabs[g]), __FILE__, __LINE__);
                d_host_slabs[g] = new_sl;
            }
        }
        max_pages = new_max_pages;
        max_slabs = new_max_slabs;
    }

    // Lazily allocate host Pinned+Mapped slabs for layer `g` up through `page_id`.
    void ensure_host_slabs(int g, int page_id) {
        const int need_slabs = (page_id >> kShadowSlabPageShift) + 1;
        if (need_slabs <= static_cast<int>(host_slabs_h[g].size())) return;
        if (need_slabs > max_slabs) {
            throw std::runtime_error("ShadowKV slab index out of bounds (" + std::to_string(need_slabs) +
                                     " > max_slabs=" + std::to_string(max_slabs) + ")");
        }
        const size_t sb = slab_bytes_per_layer();
        const size_t prev = host_slabs_h[g].size();
        while (static_cast<int>(host_slabs_h[g].size()) < need_slabs) {
            ShadowHeadPage* h_ptr = nullptr;
            ShadowHeadPage* d_ptr = nullptr;
            uint8_t is_mm = 0;
            alloc_mapped_slab(sb, h_ptr, d_ptr, is_mm);
            host_slabs_h[g].push_back(h_ptr);
            host_slabs_d[g].push_back(d_ptr);
            host_slabs_mmap[g].push_back(is_mm);
            stat_slabs_alloced++;
        }
        const size_t added = host_slabs_d[g].size() - prev;
        cuda_check(cudaMemcpy(d_host_slabs[g] + prev, host_slabs_d[g].data() + prev,
                              added * sizeof(ShadowHeadPage*), cudaMemcpyHostToDevice), __FILE__, __LINE__);
    }

    // Parallel THP+mmap pre-fault across all `num_layers` layers outside CUDA mutex, then fast cudaHostRegisterMapped!
    void ensure_host_slabs_all(int page_id) {
        const int need_slabs = (page_id >> kShadowSlabPageShift) + 1;
        if (need_slabs > max_slabs) {
            throw std::runtime_error("ShadowKV slab index out of bounds (" + std::to_string(need_slabs) +
                                     " > max_slabs=" + std::to_string(max_slabs) + ")");
        }
#ifdef __linux__
        const size_t sb = slab_bytes_per_layer();
        const size_t map_bytes = (sb + 4095ull) & ~4095ull;
        struct PendingSlab { int g; void* p; };
        std::vector<PendingSlab> pend;
        for (int g = 0; g < num_layers; ++g) {
            const int cur = static_cast<int>(host_slabs_h[g].size());
            for (int k = cur; k < need_slabs; ++k) {
                void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    pend.push_back(PendingSlab{g, p});
                } else {
                    pend.push_back(PendingSlab{g, nullptr});
                }
            }
        }
        if (pend.empty()) return;
        const size_t nt = std::min<size_t>(8, pend.size());
        if (nt > 1) {
            std::vector<std::thread> th;
            th.reserve(nt);
            for (size_t ti = 0; ti < nt; ++ti) {
                th.emplace_back([&pend, ti, nt, map_bytes]() {
                    for (size_t idx = ti; idx < pend.size(); idx += nt) {
                        void* p = pend[idx].p;
                        if (!p) continue;
                        volatile char* cp = static_cast<volatile char*>(p);
                        for (size_t off = 0; off < map_bytes; off += 4096ull) cp[off] = 0;
                    }
                });
            }
            for (auto& t : th) t.join();
        } else if (pend[0].p) {
            volatile char* cp = static_cast<volatile char*>(pend[0].p);
            for (size_t off = 0; off < map_bytes; off += 4096ull) cp[off] = 0;
        }
        size_t prev_sz[kShadowNumGlobalLayers] = {};
        for (int g = 0; g < num_layers; ++g) prev_sz[g] = host_slabs_h[g].size();
        for (const auto& ps : pend) {
            ShadowHeadPage* h_ptr = nullptr;
            ShadowHeadPage* d_ptr = nullptr;
            uint8_t is_mm = 0;
            if (ps.p && cudaHostRegister(ps.p, map_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                cuda_check(cudaHostGetDevicePointer(&d_ptr, ps.p, 0), __FILE__, __LINE__);
                h_ptr = static_cast<ShadowHeadPage*>(ps.p);
                is_mm = 1;
            } else {
                if (ps.p) munmap(ps.p, map_bytes);
                cuda_check(cudaHostAlloc(&h_ptr, sb, cudaHostAllocMapped), __FILE__, __LINE__);
                cuda_check(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0), __FILE__, __LINE__);
            }
            host_slabs_h[ps.g].push_back(h_ptr);
            host_slabs_d[ps.g].push_back(d_ptr);
            host_slabs_mmap[ps.g].push_back(is_mm);
            stat_slabs_alloced++;
        }
        for (int g = 0; g < num_layers; ++g) {
            const size_t added = host_slabs_d[g].size() - prev_sz[g];
            if (added > 0) {
                cuda_check(cudaMemcpy(d_host_slabs[g] + prev_sz[g], host_slabs_d[g].data() + prev_sz[g],
                                      added * sizeof(ShadowHeadPage*), cudaMemcpyHostToDevice), __FILE__, __LINE__);
            }
        }
#else
        for (int g = 0; g < num_layers; ++g) ensure_host_slabs(g, page_id);
#endif
    }

    static inline size_t plan_misses_smem_bytes(int bmw, bool fast_1row_sorted) {
        const size_t head_u32    = static_cast<size_t>(bmw) + static_cast<size_t>(kShadowMaxMissPerHead);
        const size_t phase_a_u32 = fast_1row_sorted ? 0ull : static_cast<size_t>(kShadowMissHtSize);
        const size_t phase_b_u32 = 4ull * static_cast<size_t>(bmw) + static_cast<size_t>(kShadowMaxMissPerHead);
        return (head_u32 + std::max(phase_a_u32, phase_b_u32)) * sizeof(uint32_t);
    }

#ifdef __CUDACC__
    inline void wait_d2h_if_busy(int g, cudaStream_t target_st) {
        if (!d2h_pending[g]) return;
        if (cudaEventQuery(shadow_d2h_ev[g]) == cudaSuccess) {
            d2h_pending[g] = false;
            d2h_all_pinned[g] = false;
        } else {
            cuda_check(cudaStreamWaitEvent(target_st, shadow_d2h_ev[g], 0), __FILE__, __LINE__);
        }
    }

    inline void wait_ready(int g, cudaStream_t compute_st) {
        if (initialized && pull_pending[g]) {
            cuda_check(cudaStreamWaitEvent(compute_st, shadow_ready_ev[g], 0), __FILE__, __LINE__);
            pull_pending[g] = false;
        }
    }

    // Called BEFORE `ink_prep_global_fp8_dsa_k_shadow` writes tokens `[pos_lo .. pos_hi]`:
    //   - 0 kernel launches on 2/4 decode steps when the pinned local window & mirror flag haven't changed!
    //   - On page boundary or prefill chunk, launches 1 tiny 8-CTA GPU kernel (`ink_shadow_gpu_prepare_write`)!
    void prepare_write_pages(
        int g, int pos_lo, int pos_hi, cudaStream_t compute_st, cudaStream_t d2h_st, bool flush_partial = false
    ) {
        if (!initialized || pos_hi < pos_lo) return;
        const int p_write_lo = pos_lo >> kShadowPageShift;
        const int p_write_hi = pos_hi >> kShadowPageShift;
        if (p_write_hi >= max_pages) {
            throw std::runtime_error("ShadowKV prepare_write_pages out of bounds: page=" +
                                     std::to_string(p_write_hi) + " >= max_pages=" + std::to_string(max_pages));
        }
        ensure_host_slabs(g, p_write_hi);

        const int sink_pages = (kShadowWSink >> kShadowPageShift);
        const int sink_hi = std::min(sink_pages - 1, p_write_hi);
        int loc_lo = std::max(0, (pos_lo - kShadowWLocal - kShadowWLocalPinPad) >> kShadowPageShift);
        const int loc_hi = p_write_hi;
        const int max_loc_pages = std::max(1, num_gpu_pages - sink_pages - 16);
        if (loc_hi - loc_lo + 1 > max_loc_pages) {
            loc_lo = loc_hi - max_loc_pages + 1;
        }
        if (p_write_lo > max_written_page[g] + 1 || p_write_hi >= num_gpu_pages || loc_lo > p_write_lo) {
            all_resident_contiguous[g] = false;
        }
        const bool tail_will_mirror = ((pos_hi & kShadowPageMask) == kShadowPageMask) || flush_partial;

        // Fast 0-launch path: inside same already-pinned, already-dirty page and not completing/mirroring yet!
        const bool same_window = (pinned_loc_lo[g] == loc_lo) && (pinned_loc_hi[g] == loc_hi) &&
                                 (p_write_lo >= loc_lo) && (p_write_hi <= loc_hi) && (pinned_loc_hi[g] >= 0);
        if (same_window && !tail_will_mirror && tail_page_dirty[g]) {
            return;
        }

        wait_d2h_if_busy(g, compute_st);
        (void)d2h_st;
        ink_shadow_gpu_prepare_write<<<kShadowKvHeads, 128, 0, compute_st>>>(
            d_pool[g], d_page_table[g], d_host_slabs[g], d_lru[g], d_stats,
            pinned_loc_lo[g], pinned_loc_hi[g],
            sink_hi, loc_lo, loc_hi,
            p_write_lo, p_write_hi, (pos_lo & kShadowPageMask),
            max_written_page[g], tail_will_mirror ? 1 : 0,
            num_gpu_pages, max_pages, bm_words);
        cuda_check(cudaGetLastError(), __FILE__, __LINE__);

        pinned_loc_lo[g] = loc_lo;
        pinned_loc_hi[g] = loc_hi;
        tail_page_dirty[g] = !tail_will_mirror;
    }

    // Called RIGHT AFTER `ink_prep_global_fp8_dsa_k_shadow` writes `[pos_lo .. pos_hi]`:
    // Mirrors completed pages asynchronously on `d2h_st` (100% overlapped with Attention + MoE)!
    // 0 launches on 3/4 decode steps!
    void mirror_written_pages_async(
        int g, int pos_lo, int pos_hi, bool flush_partial, cudaStream_t compute_st, cudaStream_t d2h_st
    ) {
        if (!initialized || pos_hi < pos_lo) return;
        const int p_write_lo = pos_lo >> kShadowPageShift;
        const int p_write_hi = pos_hi >> kShadowPageShift;
        const bool tail_complete = ((pos_hi & kShadowPageMask) == kShadowPageMask) || flush_partial;
        const int p_mirror_hi = tail_complete ? p_write_hi : (p_write_hi - 1);
        if (p_write_hi > max_written_page[g]) {
            max_written_page[g] = p_write_hi;
        }
        if (p_mirror_hi < p_write_lo) return;

        const int n_pages = p_mirror_hi - p_write_lo + 1;
        cuda_check(cudaEventRecord(shadow_write_ev[g], compute_st), __FILE__, __LINE__);
        cuda_check(cudaStreamWaitEvent(d2h_st, shadow_write_ev[g], 0), __FILE__, __LINE__);
        dim3 gm(static_cast<unsigned int>(n_pages), kShadowKvHeads, 1);
        ink_shadow_gpu_mirror_d2h<<<gm, 128, 0, d2h_st>>>(
            d_pool[g], d_page_table[g], d_host_slabs[g],
            p_write_lo, num_gpu_pages, max_pages);
        cuda_check(cudaGetLastError(), __FILE__, __LINE__);
        cuda_check(cudaEventRecord(shadow_d2h_ev[g], d2h_st), __FILE__, __LINE__);
        d2h_pending[g] = true;
        d2h_all_pinned[g] = (p_write_lo >= pinned_loc_lo[g]) && (p_write_hi <= pinned_loc_hi[g]) && (pinned_loc_hi[g] >= 0);
        stat_d2h_bytes += static_cast<uint64_t>(n_pages) * kShadowKvHeads * sizeof(ShadowHeadPage);
    }

    void flush_all_dirty_to_host(cudaStream_t compute_st, cudaStream_t d2h_st) {
        if (!initialized) return;
        for (int g = 0; g < num_layers; ++g) {
            wait_d2h_if_busy(g, compute_st);
            ink_shadow_gpu_flush_dirty<<<kShadowKvHeads, 128, 0, compute_st>>>(
                d_pool[g], d_host_slabs[g], d_lru[g], num_gpu_pages, bm_words);
            cuda_check(cudaGetLastError(), __FILE__, __LINE__);
            tail_page_dirty[g] = false;
        }
        cuda_check(cudaStreamSynchronize(compute_st), __FILE__, __LINE__);
        if (d2h_st) cuda_check(cudaStreamSynchronize(d2h_st), __FILE__, __LINE__);
    }

    // 100% Bit-Exact Prefix Rollback Truncation to `keep_tokens`:
    //   1) Waits on any pending D2H mirror / PCIe5 pull events.
    //   2) Flushes all dirty GPU pages to host slabs so host slabs are 100% authoritative for [0 .. last_kept_page].
    //   3) Invalidates all GPU mappings strictly > last_kept_page and clears pin_bm/dirty_bm
    //      while keeping resident hot pages <= last_kept_page in VRAM.
    //   4) Resets host window bookkeeping so the next `prepare_write_pages` cleanly re-pins & restores
    //      any evicted local/mid-page tail from `d_host_slabs[g]` before writing [keep_tokens ..]!
    void truncate_to(int keep_tokens, cudaStream_t compute_st, cudaStream_t d2h_st) {
        if (!initialized) return;
        if (keep_tokens <= 0) {
            reset(/*keep_tokens=*/0, compute_st);
            return;
        }
        const int last_kept_page = (keep_tokens - 1) >> kShadowPageShift;
        const bool partial_tail = ((keep_tokens & kShadowPageMask) != 0);
        (void)d2h_st;
        for (int g = 0; g < num_layers; ++g) {
            wait_d2h_if_busy(g, compute_st);
            wait_ready(g, compute_st);
            ink_shadow_gpu_flush_dirty<<<kShadowKvHeads, 128, 0, compute_st>>>(
                d_pool[g], d_host_slabs[g], d_lru[g], num_gpu_pages, bm_words);
            cuda_check(cudaGetLastError(), __FILE__, __LINE__);
            ink_shadow_gpu_truncate<<<kShadowKvHeads, 128, 0, compute_st>>>(
                d_page_table[g], d_lru[g], last_kept_page, num_gpu_pages, max_pages, bm_words);
            cuda_check(cudaGetLastError(), __FILE__, __LINE__);
            pinned_loc_lo[g] = 0;
            pinned_loc_hi[g] = -1;
            max_written_page[g] = std::min(max_written_page[g], last_kept_page);
            tail_page_dirty[g] = partial_tail;
            d2h_all_pinned[g] = false;
        }
    }

    // Zero-Roundtrip GPU ShadowKV On-Demand Pager (called right after `ink_dsa_topk_hist`):
    //   1) `ink_shadow_gpu_plan_misses`: 8 CTAs scan `d_dsa_topk`, run 1-inst `__ffs` Bitmask Clock-LRU,
    //      patch `d_page_table[g]`, and build `d_gpu_ops[g]` — 0 CPU roundtrips, 0 spin stalls!
    //   2) `ink_shadow_gpu_pull_dynamic`: 384 CTAs pull all missing pages over PCIe5 (~45 GB/s!) and
    //      auto-reset `*d_n_ops = 0` via last-CTA QKPV!
    //   3) When `copy_st != nullptr && copy_st != compute_st && defer_wait`, overlaps H2D PCIe5 pull on
    //      `copy_st` with Phase-1 Sink+Local 128p (prefill) or `ink_rel_table_fast` (decode) on `compute_st`!
    void page_in_dsa_misses(
        int g,
        const int* d_dsa_topk,
        const int* d_rpos,
        int row_off,
        int m_count,
        int k_far,
        int spin_us,
        cudaStream_t compute_st,
        cudaStream_t copy_st = nullptr,
        bool topk_sorted = true,
        bool defer_wait = false,
        bool skip_single_row_promote = false
    ) {
        (void)spin_us;
        if (!initialized || m_count <= 0 || k_far <= 0) return;
        if (all_resident_contiguous[g]) {
            // Fast 0-launch bypass: all pages [0 .. max_written_page[g]] are guaranteed VRAM-resident in d_pool[g]!
            return;
        }

        // Only stall on pending D2H if any mirrored page wasn't pinned (normal pinned chunks overlap 100%!)
        if (d2h_pending[g] && !d2h_all_pinned[g]) {
            wait_d2h_if_busy(g, compute_st);
        }
        const int n_alloc_slabs = max_slabs;
        const bool fast_1row = (m_count == 1 && topk_sorted);
        const size_t smem_bytes = plan_misses_smem_bytes(bm_words, fast_1row);
        if (fast_1row) {
            ink_shadow_gpu_plan_misses<true><<<kShadowKvHeads, 128, smem_bytes, compute_st>>>(
                d_dsa_topk, d_rpos, d_page_table[g], d_pool[g], d_host_slabs[g],
                d_lru[g], d_gpu_ops[g], d_n_ops[g], d_stats,
                row_off, 1, k_far, max_pages, num_gpu_pages, bm_words, ops_cap, n_alloc_slabs,
                admit_mode, max_promote_per_head, skip_single_row_promote);
        } else {
            ink_shadow_gpu_plan_misses<false><<<kShadowKvHeads, 128, smem_bytes, compute_st>>>(
                d_dsa_topk, d_rpos, d_page_table[g], d_pool[g], d_host_slabs[g],
                d_lru[g], d_gpu_ops[g], d_n_ops[g], d_stats,
                row_off, m_count, k_far, max_pages, num_gpu_pages, bm_words, ops_cap, n_alloc_slabs,
                admit_mode, max_promote_per_head, false);
        }
        cuda_check(cudaGetLastError(), __FILE__, __LINE__);
        if (fast_1row && skip_single_row_promote) {
            // 0 promotions enqueued (`s_n_admit == 0`, `*d_n_ops` remains 0); misses read zero-copy from host slabs.
            return;
        }

        const bool use_async_copy_st = (copy_st != nullptr) && (copy_st != compute_st);
        if (use_async_copy_st) {
            cuda_check(cudaEventRecord(shadow_plan_ev[g], compute_st), __FILE__, __LINE__);
            cuda_check(cudaStreamWaitEvent(copy_st, shadow_plan_ev[g], 0), __FILE__, __LINE__);
            ink_shadow_gpu_pull_dynamic<<<kShadowPullGrid, 128, 0, copy_st>>>(
                d_gpu_ops[g], d_n_ops[g], d_done_count[g]);
            cuda_check(cudaGetLastError(), __FILE__, __LINE__);
            cuda_check(cudaEventRecord(shadow_ready_ev[g], copy_st), __FILE__, __LINE__);
            pull_pending[g] = true;
            if (!defer_wait) {
                wait_ready(g, compute_st);
            }
        } else {
            ink_shadow_gpu_pull_dynamic<<<kShadowPullGrid, 128, 0, compute_st>>>(
                d_gpu_ops[g], d_n_ops[g], d_done_count[g]);
            cuda_check(cudaGetLastError(), __FILE__, __LINE__);
        }
    }

    // Diagnostic zero-sleep spin handoff helper: scans misses into `h_pkt[g]` for host inspection.
    int collect_misses_to_host(
        int g, const int* d_dsa_topk, const int* d_rpos,
        int row_off, int k_far, int spin_us, cudaStream_t compute_st
    ) {
        if (!initialized) return 0;
        const uint64_t seq = ++pkt_seq[g];
        ink_shadow_collect_misses<<<1, 256, 0, compute_st>>>(
            d_dsa_topk, d_rpos, d_page_table[g], d_pkt[g], row_off, k_far, max_pages, seq);
        cuda_check(cudaGetLastError(), __FILE__, __LINE__);
        if (spin_us > 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
            for (int iter = 0;; ++iter) {
                if (__atomic_load_n(&h_pkt[g]->ready_seq, __ATOMIC_ACQUIRE) >= seq) break;
                if ((iter & 63) == 63 && std::chrono::steady_clock::now() >= deadline) {
                    cuda_check(cudaStreamSynchronize(compute_st), __FILE__, __LINE__);
                    break;
                }
                cpu_relax();
            }
        } else {
            cuda_check(cudaStreamSynchronize(compute_st), __FILE__, __LINE__);
        }
        int tot = 0;
        for (int h = 0; h < kShadowKvHeads; ++h) tot += h_pkt[g]->n_miss[h];
        return tot;
    }
#endif  // __CUDACC__
};

}  // namespace inkd
