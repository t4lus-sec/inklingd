#pragma once
// Inkling-2-Small Blackwell sm_120a Native Inference & Hillclimbing Engine (inkd).
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "expert_store.hpp"
#include "inkd_h1.hpp"
#include "inkd_lora.cuh"
#include "inkd_shadow_kv.hpp"
#include "inkd_suffix_draft.hpp"
#include "inkd_vision_spans.hpp"
#include "safetensors.hpp"

namespace inkd {

struct SampleFastScratch;

#ifndef INKD_L2_PREFETCH_RANGE_DEFINED
#define INKD_L2_PREFETCH_RANGE_DEFINED
struct L2PrefetchRange {
    const void* p;
    uint64_t bytes;
};
#endif

enum class DenseFormat { BF16 = 0, NF12 = 1, FP8 = 2, NVFP4 = 3, MXFP8 = 4 };

struct LinearWeight {
    int N = 0, K = 0;
    DenseFormat fmt = DenseFormat::BF16;
    uint16_t* d_bf16 = nullptr;       // [N, K] BF16 (when fmt == BF16)
    uint32_t* d_nf12_q = nullptr;     // [N, (K/32)*12] uint32 (when fmt == NF12)
    half* d_nf12_s = nullptr;         // [N, K/32] fp16
    __nv_fp8_e4m3* d_fp8 = nullptr;   // [N, K] fp8 (when fmt == FP8 or MXFP8)
    float* d_fp8_s = nullptr;         // [N] fp32 row scales (when fmt == FP8)
    uint8_t* d_mxfp8_s = nullptr;     // swizzled 128x4 UE8M0 scales (when fmt == MXFP8)
    size_t mxfp8_s_bytes = 0;
    uint32_t* d_nvfp4_q = nullptr;    // [N, K/8] uint32 (when fmt == NVFP4)
    uint8_t* d_nvfp4_s = nullptr;     // [N, K/16] E4M3 micro-scales
    float* d_nvfp4_g = nullptr;       // [N] fp32 row global scales

    void free_dev() {
        if (d_bf16) { cudaFree(d_bf16); d_bf16 = nullptr; }
        if (d_nf12_q) { cudaFree(d_nf12_q); d_nf12_q = nullptr; }
        if (d_nf12_s) { cudaFree(d_nf12_s); d_nf12_s = nullptr; }
        if (d_fp8) { cudaFree(d_fp8); d_fp8 = nullptr; }
        if (d_fp8_s) { cudaFree(d_fp8_s); d_fp8_s = nullptr; }
        if (d_mxfp8_s) { cudaFree(d_mxfp8_s); d_mxfp8_s = nullptr; }
        if (d_nvfp4_q) { cudaFree(d_nvfp4_q); d_nvfp4_q = nullptr; }
        if (d_nvfp4_s) { cudaFree(d_nvfp4_s); d_nvfp4_s = nullptr; }
        if (d_nvfp4_g) { cudaFree(d_nvfp4_g); d_nvfp4_g = nullptr; }
    }
    size_t vram_bytes() const {
        if (fmt == DenseFormat::BF16) return static_cast<size_t>(N) * K * 2;
        if (fmt == DenseFormat::NF12) return static_cast<size_t>(N) * (K / 32) * (12 * 4 + 2);
        if (fmt == DenseFormat::NVFP4) return static_cast<size_t>(N) * (K / 2) + static_cast<size_t>(N) * (K / 16) + static_cast<size_t>(N) * 4;
        if (fmt == DenseFormat::MXFP8) return static_cast<size_t>(N) * K + mxfp8_s_bytes;
        return static_cast<size_t>(N) * K + static_cast<size_t>(N) * 4;
    }
};

struct LayerDenseWeights {
    bool is_global = false;
    bool is_boundary = false;
    int blocks_in = 0;

    // AttnRes queries: layer > 0 has attn_q ([1, H] local or [3, H] global); all layers have mlp_q ([1, H])
    float* d_attn_q = nullptr;  // F32
    float* d_mlp_q = nullptr;   // F32

    // Input norms
    uint16_t* d_attn_norm = nullptr;  // local
    uint16_t* d_q_norm = nullptr;     // global
    uint16_t* d_k_norm = nullptr;     // global
    uint16_t* d_v_norm = nullptr;     // global
    uint16_t* d_mlp_norm = nullptr;

    // Fused attention projections (subject to BF16/NF12!):
    //   Local layers (40): w_fused = [wq(6144), wk(1024), wv(1024), wr(768), gate(6144)] -> 15104 x H (1 launch!)
    //   Global layers (8): w_fused = [wq(6144), wr(768), gate(6144)] -> 13056 x H, plus wk & wv (separate k/v norms!)
    LinearWeight w_fused, wk, wv, wo;
    uint16_t* d_sink_w = nullptr;      // [48, H] BF16 (tiny: 0.44 MB)
    uint16_t* d_q_scale = nullptr;     // [48, 128] BF16
    uint16_t* d_rel_scale = nullptr;   // [48, 16] BF16
    uint16_t* d_rel_proj = nullptr;    // [16, 1024] BF16

    // K/V short convs
    uint16_t* d_k_sconv_w = nullptr;   // local [1024, 4] or global static_w [4, 1024]
    uint16_t* d_v_sconv_w = nullptr;
    uint16_t* d_k_sconv_proj = nullptr;// global [32, H] BF16
    uint16_t* d_v_sconv_proj = nullptr;

    // Post-attn & post-mlp short convs
    uint16_t* d_attn_sconv_w = nullptr;// [H, 4] BF16
    uint16_t* d_mlp_sconv_w = nullptr; // [H, 4] BF16

    // Router (ALWAYS BF16 + F32 bias!)
    uint16_t* d_router_w = nullptr;    // [384, H] BF16
    float* d_router_bias = nullptr;    // [384] F32
};

struct MtpLayerWeights {
    bool is_global = false;
    uint16_t* d_dflare_norm = nullptr;
    uint16_t* d_input_norm = nullptr;
    uint16_t* d_post_norm = nullptr;
    uint16_t* d_q_norm = nullptr;
    uint16_t* d_k_norm = nullptr;
    uint16_t* d_k_norm_ctx = nullptr;
    LinearWeight qkv_proj, ctx_kv_proj, o_proj;
    LinearWeight gu_proj, down_proj;
};

struct MtpWeights {
    bool loaded = false;
    DenseFormat fmt = DenseFormat::BF16;
    float* d_fuse_alpha = nullptr;     // [6, 8] F32 (converted from BF16 fuse_weight)
    uint16_t* d_mask_embed = nullptr;  // [H] BF16
    uint16_t* d_norm = nullptr;        // [H] BF16
    uint16_t* d_markov_dflare = nullptr; // [H] BF16
    uint16_t* d_hidden_out_w = nullptr;// [H, 256] BF16
    uint16_t* d_hidden_out_b = nullptr;// [H] BF16
    uint16_t* d_fold = nullptr;        // [UNPADDED_VOCAB, 256] BF16 (used only when mtp_fmt == BF16)
    __nv_fp8_e4m3* d_fold_fp8 = nullptr; // [UNPADDED_VOCAB, 256] FP8 E4M3 (51.2 MB -> saves +50.4 MB VRAM & 2x bandwidth!)
    float* d_fold_s = nullptr;         // [UNPADDED_VOCAB] FP32 row scales for d_fold_fp8
    uint16_t* d_fbias = nullptr;       // [UNPADDED_VOCAB] or [hot_vocab_size] BF16 (folded unembed @ hidden_out_b!)
    uint16_t* d_markov_w1 = nullptr;   // [201024, 256] BF16
    uint16_t* d_rnn_proj_w = nullptr;  // [768, 9728] BF16
    uint16_t* d_rnn_proj_b = nullptr;  // [768] BF16
    int hot_vocab_size = 0;            // >0 when --mtp-hot-vocab is active (100% lossless permuted draft head!)
    LinearWeight unembed_hot;          // [hot_vocab_size, H] NVFP4/FP8/BF16 draft LM head
    int* d_hot_vocab_ids = nullptr;    // [hot_vocab_size] local_id -> full vocab ID in [0..UNPADDED_VOCAB-1]
    int* d_full_to_hot = nullptr;      // [UNPADDED_VOCAB] full vocab ID -> local_id in [0..hot_vocab_size-1] or -1
    MtpLayerWeights layers[5];
    size_t vram_bytes = 0;
};

#ifndef INKD_ELASTIC_SWA_DESC_DEFINED
#define INKD_ELASTIC_SWA_DESC_DEFINED
struct ElasticSlotSwaDesc {
    uint16_t* kc;
    uint16_t* vc;
};
#endif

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

struct EngineConfig {
    std::string model_dir;
    std::string hot_map_path;
    int max_context = 16384;
    int kv_init_context = 0;           // Dynamic KV ring initial capacity (0=auto: 131072 when max_context>131072 & num_slots==1, else max_context)
    int scratch_context = 0;           // Optional asymmetric Bank 1 pure-VRAM scratch KV cap (e.g. 32768) to isolate short side-calls from Bank 0!
    int max_batch_rows = 128;          // prefill chunk size (default 128, can hillclimb to 256/512!)
    int layer_major_rows = 0;          // Layer-Major whole-prompt MoE super-chunk rows (0=off, e.g. 8192 or 16384; 0 extra VRAM!)
    double vram_expert_gib = 82.0;
    double vram_headroom_gib = 0.60;   // Auto-pack VRAM safety cushion for CUDA Graphs + runtime overhead
    double pinned_ram_gib = 140.0;
    double ram_expert_gib = -1.0;      // Optional RAM expert cap in GiB (<0 = unlimited/all non-VRAM in RAM; >=0 = Cold-NVMe tail!)
    DenseFormat dense_fmt = DenseFormat::BF16;
    DenseFormat mtp_fmt = DenseFormat::BF16;
    bool enable_mtp = false;
    bool overlap_experts = true;
    bool enable_dyn_cache = true;
    bool enable_graphs = true;         // CUDA Graph capture for 48L decode 2a..2f (ds41d Change 106, kills ~800 launches/step!)
    bool fold_fp8 = false;             // Quantize Markov d_fold to FP8 (saves 50MB; default false=exact BF16 vec4 for max MTP acc!)
    bool mtp_device_chain = true;      // ds41d Ch. 154: full 5-layer MTP draft + Markov walk in ONE CUDA Graph (--mtp-device-chain 0|1)
    bool suffix_draft = true;          // ds41d Ch. 72: exact suffix drafting from live context when MTP active (--suffix-draft 0|1)
    int mtp_vocab_cut = 0;             // ds41d Ch. 151: prune ONLY MTP draft LM head to first N aligned IDs (0=full vocab)
    std::string mtp_hot_vocab;         // Permuted hot-vocab draft head: integer N (e.g. "32768", "40960") or file path
    std::string mtp_weights_path;      // Optional alternate MTP safetensors path (default: <model_dir>/mtp.safetensors)
    bool h1_enable = false;            // ds41d Ch. 47: exact stopping-time mid-forward MTP verify-row cutoff (--h1 0|1, opt-in)
    double h1_theta = 2.5;             // ds41d Ch. 47: H1 extrapolated cost/worth threshold (--h1-theta)
    double h1_accept = 0.73;           // ds41d Ch. 47: expected per-draft acceptance rate a
    double h1_tok_ms = 24.0;           // ds41d Ch. 47: marginal ms value of one accepted token
    double h1_ram_ms = 0.24;           // ds41d Ch. 47: private cold-RAM expert load cost in ms
    float mtp_stop_conf = 0.0f;
    float mtp_ze_tau = 0.85f;          // Zero-Entropy dynamic extra depth: extend 4->5..7 when p_max[s] >= tau (0=off, 100% unbiased!)
    float mtp_ze_cum_min = 0.55f;      // Minimum cumulative survival prod_{k<=s} p_max[k] to extend past base depth        // Confidence-gated adaptive verify depth threshold (0=disabled, e.g. 0.25..0.40, 100% lossless!)
    int mtp_min_depth = 2;             // Minimum verified draft tokens when mtp_stop_conf > 0
    float mtp_draft_temp_scale = 0.0f; // Lossless Leviathan draft temp scale (0=exact one-hot greedy draft; 0.4-0.6=sharpened stochastic q_draft; 1.0=full temp)
    int lookahead_max = 0;             // max speculative next-layer RAM experts prefetched during dense+attn (ds41d Ch 18/21/141)
    int lookahead_min_layer = 4;       // start lookahead from layer L (earlier layers have larger attn shift)
    int load_threads = 10;
    bool profile = false;
    bool event_profile = false;        // Zero-overhead async cudaEvent step breakdown (keeps CUDA Graphs ON!)
    std::string dsa_weights_path;      // Gate-2: 8-layer GQA-8 r=32 LSE Lightning Indexer binary weights
    int dsa_topk = 2048;               // Gate-2: per-KV-head top-K far keys (in addition to W_SINK=64 + W_LOCAL=1024)
    float dsa_virt_c = 0.25f;          // Gate-2: 1-virtual-summary-token cumulant offset (< -100 disables)
    bool kv_fp8 = false;               // Gate-2: FP8 E4M3 Global KV cache (4.06 GiB @ 256K vs 8.0 GiB BF16!)
    bool shadow_kv = false;            // 100% Lossless ShadowKV + DSA paged hot-VRAM / lazy pinned-RAM cold KV (--shadow-kv 0|1)
    int shadow_kv_cache_tokens = kShadowDefaultCacheTokens;// Per-KV-head GPU hot KV cache size in tokens (98304 -> 12,288 8-tok pages/head = ~1.56 GiB / 8L!)
    int scratch_shadow_cache_tokens = 16384; // Bank-1 ShadowKV GPU hot KV cache tokens/head (16384 -> ~0.26 GiB / 8L, saves ~3.8 GiB VRAM @ 256K!)
    int shadow_kv_admit_mode = 2;  // 0=all, 1=anchor-or-2hit, 2=2hit-only on m_count>=2 MTP steps (eliminates 8x draft outlier thrash!)
    int shadow_kv_max_promote = 384; // Max Clock-LRU page promotions per (layer,head) per MTP step (0=uncapped)
    std::string adapter_path;          // Optional hot-loadable L0..47 LoRA + router + AttnRes query safetensors adapter
    int num_slots = 1;                 // Option A+: 1 = legacy single-slot (0 extra VRAM); 2..8 = continuous multi-slot KV + conv banks
    int l2_prefetch = 1;               // ds41d Ch. 127: async Blackwell L2 cache prefetch of dense projections (0=off, 1=normal, 2=evict_last)
    int l2_prefetch_mib = 48;          // ds41d Ch. 127: per-stage L2 prefetch budget in MiB (default 48 MiB of 128 MiB L2)
    int moe_spin_us = 2000;            // ds41d Ch. 83: zero-sleep spin timeout in microseconds on decode route/step handoff (0=sleep)
    int gpu_route = 1;                 // ds41d Ch. 83: GPU-side decode route planning + mapped handoff (0=off, 1=on, 2=check)
    bool loop_b5 = false;              // --loop-b5 0|1 (pins L30..35 EXL3 experts in VRAM & enables Phase-2 B5 loop)
    bool loop_b5_disabled = false;     // Explicit --loop-b5 0 disables loop_b5 even if adapter contains loop_b5.*
    float loop_b5_tau_halt = 0.5f;     // --loop-b5-tau-halt (skip Pass 2 on deterministic decode when p_loop < tau)
    bool loop_b5_prefill_t2 = true;    // --loop-b5-prefill-t2 (force T=2 on prefill rows > MTP_BLOCK)
    bool loop_b5_stochastic = false;   // --loop-b5-stochastic (Stage-2B RL Bernoulli a_t ~ Bernoulli(p_loop))
    bool loop_b5_sparse_p2 = true;     // --loop-b5-sparse-p2 (compact active T=2 rows only during MTP Pass 2)
    int loop_b5_pin_mode = 0;          // --loop-b5-pin-mode (0=auto [knapsack if calibrated hot-map, else full], 1=full, 2=knapsack)
    bool batch_suffix_draft = false;   // --batch-suffix-draft 0|1 (multi-slot B>1 lossless suffix copy-drafting; 0 VRAM when num_slots==1!)
    int batch_spec_depth = 3;          // --batch-spec-depth K (max suffix draft tokens per slot, 1..3; total verify rows <= 32)
    std::string shared_experts_path;   // --shared-experts <path> (48L grafted shared experts + top-6 routed_scale)
    DenseFormat shared_fmt = DenseFormat::NVFP4; // --shared-fmt nvfp4|mxfp8|bf16 (NVFP4 = 0.85 GiB VRAM!)
    bool keep_mlp_normed_separate = false; // prevents d_mlp_normed aliasing d_ex_xd when shared experts or dump active
    std::string steer_vec_path;        // --steer-vec <path.bin> ([48, H] FP32 unit directions for clamped ablation/steering)
    float steer_scale = 0.0f;          // --steer-scale <float> (0=off; 1.0=orthogonal ablation of assistant-mask direction)
    int steer_l0 = 12;                 // --steer-l0 <int> (first layer inclusive)
    int steer_l1 = 47;                 // --steer-l1 <int> (last layer inclusive)
    int steer_mode = 0;                // --steer-mode (0=clamped ReLU ablation, 1=full proj ablation, 2=constant additive)
    int elastic_bank1_max_slots = 0;       // --elastic-bank1-max-slots (0=off, bit-for-bit legacy; 1..8=Elastic Bank-1 Pool)
    int elastic_bank1_total_context = 524288; // --elastic-bank1-total-context (default 512K shared across active Bank-1 slots)
    int elastic_bank1_init_ring = 8192;    // --elastic-bank1-init-ring (default 8K initial per-slot ring capacity)
};

struct SharedExpertsState {
    static constexpr int kSharedTileRows = 512;
    bool active = false;
    int k_eff = 8;
    DenseFormat fmt = DenseFormat::NVFP4;
    LinearWeight gu_proj[kNumLayers];    // [2*kInter=4608, H=4608] concatenated [gate; up]
    LinearWeight down_proj[kNumLayers];  // [H=4608, kInter=2304]
    float routed_scale[kNumLayers] = {};
    uint16_t* d_sh_gu = nullptr;         // [scratch_tile_rows, 2*kInter] BF16 (tiled to bound prefill VRAM!)
    uint16_t* d_sh_mid = nullptr;        // [scratch_tile_rows, kInter] BF16 (tiled to bound prefill VRAM!)
    uint16_t* d_sh_out = nullptr;        // [scratch_cap_rows, H] BF16
    int scratch_cap_rows = 0;
    int scratch_tile_rows = 0;
    size_t vram_bytes = 0;
};

struct SharedDumpConfig {
    bool active = false;
    std::string out_dir;
    int stride = 8;
    int doc_idx = 0;
    float* d_wts_k6_unit = nullptr;      // [cap_rows, 8] FP32
    float* d_mlp_out_k6_f32 = nullptr;   // [cap_rows, H] FP32
    int cap_rows = 0;
    uint64_t dumped_rows[kNumLayers] = {};
};

struct DsaDumpConfig {
    bool active = false;
    std::string out_dir;
    int total_len = 0;
    int q_min_pos = 1088;
    int q_stride = 8;
    int q_tail = 128;        // always include final q_tail positions (e.g. NIAH query / eval tail)
    bool dump_qin = true;
    bool dump_v = false;
    std::vector<int> q_pos_recorded;
};

struct LoopProbeConfig {
    bool active = false;
    int l_start = -1;      // inclusive, multiple of 6
    int l_end = -1;        // inclusive, l_end % 6 == 5
    int mode = 0;          // 0 = carry-in blend, 1 = ouro blend-out (restoring prelude d_blocks[B_start])
    float gamma = 0.0f;    // blend factor in [0, 1]
    double last_p1_p2_cos = 0.0;
    double last_p1_p2_rel_delta = 0.0;
};

struct StepProfile {
    double dense_ms = 0;
    double attn_ms = 0;
    double sconv_ar_ms = 0;
    double router_ms = 0;
    double expert_stage_ms = 0;
    double expert_compute_ms = 0;
    double unembed_ms = 0;
    double mtp_absorb_ms = 0;
    double mtp_draft_ms = 0;
    double total_ms = 0;
    int calls = 0;
    void reset() { *this = StepProfile{}; }
};

struct EventProfile {
    double embed_ms = 0;
    double front_ms = 0;       // CUDA-graphed 2a..2f (dense + attn + sconv + router)
    double rot_route_ms = 0;   // rot_in + GPU route wait + host staging gap
    double vram_moe_ms = 0;    // VRAM EXL3 gu + swiglu + down
    double stall_gu_ms = 0;    // GPU wait on stage_gu_ready_ev (RAM gate+up H2D stall)
    double ram_gu_ms = 0;      // RAM EXL3 gu + swiglu
    double stall_dn_ms = 0;    // GPU wait on stage_ready_ev (RAM down H2D stall)
    double ram_dn_ms = 0;      // RAM EXL3 down
    double promo_ms = 0;       // finish_layer_promotions (D2H wait + D2D + 9KB H2D)
    double tail_ms = 0;        // down_combine + mlp_sconv + L2 prefetch join
    double unembed_ms = 0;     // final AttnRes + unembed + top1
    double mtp_abs_ms = 0;     // mtp_absorb GPU time
    double mtp_draft_ms = 0;   // mtp_draft GPU time (CUDA-graphed!)
    double host_total_ms = 0;  // wall ms of forward_chunk_impl
    uint64_t nr_hist[8] = {};  // layers with nr=0,1,2,3,4,5,6,7+
    int calls = 0;
    int mtp_calls = 0;
    void reset() { *this = EventProfile{}; }
};

struct SpecStats {
    uint64_t copy_steps = 0;
    uint64_t copy_drafted = 0;
    uint64_t copy_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t h1_cuts = 0;
    uint64_t h1_rows_saved = 0;
    void reset() { *this = SpecStats{}; }
};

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

#ifndef INKD_MTP_VERIFY_ROW_OUT_DEFINED
#define INKD_MTP_VERIFY_ROW_OUT_DEFINED
struct alignas(16) MtpVerifyRowOut {
    float p_draft;     // exact acceptance probability of draft_id in truncated target dist (0..1)
    int   residual_id; // exact Gumbel-max sample from truncated target \ {draft_id}
    int   full_id;     // exact Gumbel-max sample from full truncated target (used for bonus row)
    int   argmax_id;   // exact argmax
    float lp_draft;    // exact log_softmax(softcap(logits) / eff_temp)[draft_id]
    float lp_residual; // exact log_softmax(softcap(logits) / eff_temp)[residual_id]
    float lp_full;     // exact log_softmax(softcap(logits) / eff_temp)[full_id]
    float pad;
};
#endif

#ifndef INKD_BATCH_VERIFY_ROW_OUT_DEFINED
#define INKD_BATCH_VERIFY_ROW_OUT_DEFINED
struct alignas(16) BatchVerifyRowOut {
    float p_draft;     // exact acceptance probability of draft_id in truncated target dist (0..1)
    int   residual_id; // exact Gumbel-max sample from truncated target \ {draft_id}
    int   full_id;     // exact Gumbel-max sample from full truncated target (used for bonus / no-draft row)
    int   argmax_id;   // exact argmax
    float lp_draft;    // exact log_softmax(softcap(logits) / eff_temp)[draft_id]
    float lp_residual; // exact log_softmax(softcap(logits) / eff_temp)[residual_id]
    float lp_full;     // exact log_softmax(softcap(logits) / eff_temp)[full_id]
    float pad;
};
#endif

struct BatchStepInput {
    int slot_id = 0;
    int token_id = 0;
    float temp = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 42;
};

struct BatchStepOutput {
    int next_token = 0;
    float logprob = 0.0f;  // exact log_softmax(logits / temp)[next_token] for RLVR TIS-CISPO!
    float p_loop = 0.0f;   // sigmoid(halt_mlp(RMSNorm(h_1))) when loop_b5.active
    uint8_t loop_action = 0; // 0 = T=1 halted, 1 = T=2 executed
};

struct MixedSegment {
    int slot_id = 0;
    bool append = true;
    bool is_decode = false;    // true: 1-tok decode slot (decode B5 gating + always sampled)
    bool sample_last = true;   // true: compute logits + exact GPU sample/logprob for segment's last token
    float temp = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 42;
    std::vector<int> tokens;
};

struct MixedStepResult {
    int slot_id = 0;
    int pos = 0;
    bool sampled = false;
    int next_token = 0;
    float logprob = 0.0f;
    float p_loop = 0.0f;
    uint8_t loop_action = 0;
};

struct BatchSpecSlotInput {
    int slot_id = 0;
    int token_id = 0;
    float temp = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 42;
    int max_emit = 1000000;
};

struct BatchSpecSlotOutput {
    int slot_id = 0;
    std::vector<int> tokens;            // 1..K+1 emitted tokens (exact target distribution!)
    std::vector<float> logprobs;        // exact FP32 target log_softmax for every emitted token
    std::vector<float> p_loops;         // exact B5 p_loop per emitted token (when loop_b5.active)
    std::vector<uint8_t> loop_actions;  // exact B5 loop_action per emitted token (when loop_b5.active)
    std::vector<int> committed_tokens;  // exact tokens physically stepped into KV/sconv (for SlotPrefixCache sync!)
};

class InklingEngine {
public:
    static constexpr int H = 4608;
    static constexpr int Q_HEADS = 48;
    static constexpr int KV_HEADS = 8;
    static constexpr int HEAD_DIM = 128;
    static constexpr int Q_DIM = Q_HEADS * HEAD_DIM;   // 6144
    static constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 1024
    static constexpr int D_REL = 16;
    static constexpr int REL_DIM = Q_HEADS * D_REL;    // 768
    static constexpr int REL_EXTENT = 1024;
    static constexpr int SWA_WIN = 1024;
    static constexpr int SWA_RING = 2 * SWA_WIN; // 2048: supports 1024-row micro-tiled SWA prefill with zero ring wraparound (+0.16 GiB)!
    static constexpr int VOCAB = 201024;
    static constexpr int UNPADDED_VOCAB = 200058;
    static constexpr int MTP_LAYERS = 5;
    static constexpr int MTP_INTER = 18432;
    static constexpr int MTP_BLOCK = 8;
    static constexpr int MTP_RANK = 256;
    static constexpr int kMaxSlotsCap = 8;
    static constexpr int kBatchSpecMaxRows = 32;

    EngineConfig cfg;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    struct LtMxfp8Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lB = nullptr;
        cublasLtMatrixLayout_t lC = nullptr;
        cublasLtMatrixLayout_t lD = nullptr;
        cublasLtMatmulAlgo_t algo{};
        size_t ws_bytes = 0;
    };
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_algo_cache;
    std::unordered_map<uint64_t, LtMxfp8Plan> lt_mxfp8_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> layer_graph_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> final_graph_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_markov_graph_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_draft_graph_cache;
    float* d_one_f32 = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t copy_stream2 = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaStream_t pick_stream = nullptr;
    cudaStream_t l2_prefetch_stream = nullptr;
    cudaEvent_t l2_fork_ev = nullptr;
    cudaEvent_t l2_join_ev = nullptr;
    cudaEvent_t final_done_ev = nullptr;
    cudaEvent_t embed_h2d_ev = nullptr;
    bool embed_h2d_pending = false;
    cudaEvent_t pick_ready_ev = nullptr;
    cudaEvent_t pick_d2h_ev = nullptr;
    cudaEvent_t la_start_ev = nullptr;
    cudaEvent_t la_ready_ev = nullptr;
    cudaEvent_t la_d2h_ev = nullptr;
    cudaEvent_t stage_gu_ready_ev = nullptr;
    cudaEvent_t stage_ready_ev = nullptr;
    cudaEvent_t down_done_ev = nullptr;       // slot 0 (also shared by prefill)
    cudaEvent_t down_done_ev_alt = nullptr;   // slot 1 for 2-slot ping-pong decode!
    cudaEvent_t promo_done_ev[2] = {};        // async d2h_stream promotion done per ping-pong slot!
    cudaEvent_t d2h_evict_ev = nullptr;
    cudaEvent_t wave_ready_ev[kMaxPrefillWaves] = {};
    cudaEvent_t wave_aux_ev[kMaxPrefillWaves] = {};
    cudaEvent_t wave_done_ev[2] = {};  // 2-wave ping-pong slot compute-finished events!
    struct LayerMajorHostSlab {
        int cap_rows = 0;
        uint16_t* h_blocks = nullptr;   // [8, cap_rows, H] BF16
        float*    h_rrs = nullptr;      // [8, cap_rows] FP32
        uint16_t* h_buf_a = nullptr;    // [cap_rows, H] BF16 (time-shared p_in -> mlp_normed -> p_out)
        float*    h_partial = nullptr;  // [cap_rows, H] FP32
        int*      h_pick = nullptr;     // [cap_rows, 8] int32
        float*    h_wts = nullptr;      // [cap_rows, 8] FP32
        cudaEvent_t meta_ev[2] = {};
        cudaEvent_t sub_meta_ev = nullptr;
        size_t host_bytes = 0;
        void ensure(int req_rows, int H_dim) {
            if (req_rows <= cap_rows) return;
            free_all();
            cap_rows = req_rows;
            const size_t b_blk = static_cast<size_t>(8) * cap_rows * H_dim * sizeof(uint16_t);
            const size_t b_rrs = static_cast<size_t>(8) * cap_rows * sizeof(float);
            const size_t b_ba  = static_cast<size_t>(cap_rows) * H_dim * sizeof(uint16_t);
            const size_t b_par = static_cast<size_t>(cap_rows) * H_dim * sizeof(float);
            const size_t b_pk  = static_cast<size_t>(cap_rows) * 8 * sizeof(int);
            const size_t b_wt  = static_cast<size_t>(cap_rows) * 8 * sizeof(float);
            INKD_CUDA_CHECK(cudaHostAlloc(&h_blocks, b_blk, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_rrs, b_rrs, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_buf_a, b_ba, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_partial, b_par, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_pick, b_pk, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_wts, b_wt, cudaHostAllocDefault));
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&meta_ev[0], cudaEventDisableTiming));
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&meta_ev[1], cudaEventDisableTiming));
            INKD_CUDA_CHECK(cudaEventCreateWithFlags(&sub_meta_ev, cudaEventDisableTiming));
            host_bytes = b_blk + b_rrs + b_ba + b_par + b_pk + b_wt;
            fprintf(stderr, "[inkd-lm] Allocated lazy Layer-Major pinned host slab (G_cap=%d): %.1f MiB host RAM, 0.0 MiB VRAM\n",
                    cap_rows, host_bytes / double(1ull << 20));
        }
        void free_all() {
            if (h_blocks)  { cudaFreeHost(h_blocks);  h_blocks = nullptr; }
            if (h_rrs)     { cudaFreeHost(h_rrs);     h_rrs = nullptr; }
            if (h_buf_a)   { cudaFreeHost(h_buf_a);   h_buf_a = nullptr; }
            if (h_partial) { cudaFreeHost(h_partial); h_partial = nullptr; }
            if (h_pick)    { cudaFreeHost(h_pick);    h_pick = nullptr; }
            if (h_wts)     { cudaFreeHost(h_wts);     h_wts = nullptr; }
            for (int i = 0; i < 2; ++i) { if (meta_ev[i]) { cudaEventDestroy(meta_ev[i]); meta_ev[i] = nullptr; } }
            if (sub_meta_ev) { cudaEventDestroy(sub_meta_ev); sub_meta_ev = nullptr; }
            cap_rows = 0;
            host_bytes = 0;
        }
    };
    LayerMajorHostSlab lm_slab;
    void* d_cublas_ws = nullptr;       // Shared 32 MiB cuBLAS + cuBLASLt workspace (prevents hidden lazy cuBLAS allocs!)
    std::string unembed_shard_path;    // Dense shard path for 36 MiB tiled BF16 MTP fold (eliminates 1.72 GiB init spike!)
    size_t unembed_file_off = 0;

    // ds41d Ch. 127: per-layer L2 prefetch ranges (front: w_fused/wk/wv; post: wo/router_w)
    static constexpr int kL2MaxSlots = 8;
    L2PrefetchRange* d_l2_front_ranges = nullptr;
    L2PrefetchRange* d_l2_post_ranges = nullptr;
    int l2_front_count[kNumLayers] = {};
    int l2_post_count[kNumLayers] = {};
    int l2_front_ctas[kNumLayers] = {};
    int l2_post_ctas[kNumLayers] = {};
    int l2_sm_count = 0;

    // Top-level weights
    MappedSafetensors embed_shard;     // Read-only MAP_SHARED mmap of embed shard (saves 1.73 GiB pinned host RAM!)
    bool h_embed_is_mmap = false;
    uint16_t* h_embed = nullptr;       // mmap'd [201024, 4608] BF16 (0 pinned host RAM, 0 VRAM!)
    uint16_t* d_embed_norm = nullptr;  // [H] BF16
    uint16_t* d_final_norm = nullptr;  // [H] BF16
    float* d_output_query = nullptr;   // [H] F32
    LinearWeight unembed;              // [201024, H] BF16/NF12

    LayerDenseWeights dense[kNumLayers];
    ExpertStore expert_store;
    MtpWeights mtp;
    LoraAdapterState lora;
    LoopB5State loop_b5;
    AdapterBaseBackup adapter_base_backup;

    // KV caches (40 SWA layers ring=layer_swa_ring[l] [default 2048; L30..34 enlarged for single-slot Loop-B5 large chunks],
    // 8 Global layers dynamic ring=kv_init_ring..max_context_limit BF16 or FP8!)
    int layer_swa_ring[kNumLayers] = {};
    int global_ring = 0;
    int arena_ring_cap = 0;
    int max_context_limit = 0;
    int kv_init_ring = 0;
    size_t shared_arena_bytes = 0;
    size_t global_kv_bytes = 0;
    uint64_t stat_kv_grows = 0;
    uint64_t stat_kv_shrinks = 0;
    int max_swa_segs = 1;
    uint16_t* d_kc[kNumLayers] = {};
    uint16_t* d_vc[kNumLayers] = {};
    __nv_fp8_e4m3* d_kc_fp8[8] = {};
    half* d_kc_sf[8] = {};
    __nv_fp8_e4m3* d_vc_fp8[8] = {};
    half* d_vc_sf[8] = {};
    bool shadow_kv_active = false;
    ShadowKvManager shadow_kv;

    // Gate-2: 8-Layer GQA-8 r=32 LSE DSA Lightning Indexer weights + FP8 key cache + arena scratch
    bool dsa_enabled = false;
    int dsa_m_tile = 32;
    int dsa_slab_super_rows = 0;       // Max super-tile rows for 0-VRAM Flash-ShadowKV Slab-Streamed Prefill
    int dsa_part_cap_rows = 0;         // Max rows fitting in d_part_o / d_part_ml for non-slab DSA prefill
    int dsa_topk_cap_rows = 0;         // Max rows fitting in d_dsa_topk tail of shared arena
    float* d_slab_part_o = nullptr;    // [dsa_slab_super_rows, 48, 128] (aliases d_dsa_scores in Phase 2/3)
    float2* d_slab_part_ml = nullptr;  // [dsa_slab_super_rows, 48] (aliases d_dsa_scores in Phase 2/3)
    float* d_dsa_wk[8] = {};           // [8, 128, 32]
    float* d_dsa_wq[8] = {};           // [48, 128, 32]
    float* d_dsa_alpha[8] = {};        // [48]
    float* d_dsa_qb[8] = {};           // [48]
    __nv_fp8_e4m3* d_dsa_idx_k[8] = {};// [8, global_ring, 32]
    half* d_dsa_idx_ks[8] = {};        // [8, global_ring]
    float* d_dsa_ksum[8] = {};         // [8, dsa_max_blks, 128] causal block prefix sum for virtual summary token!
    float* d_dsa_vsum[8] = {};         // [8, dsa_max_blks, 128]
    int dsa_max_blks = 0;
    int dsa_prefix_blks_done[8] = {};
    __nv_fp8_e4m3* d_dsa_idx_q = nullptr; // [max_rows, 48, 32] (in A_sub_attn)
    float* d_dsa_idx_qs = nullptr;     // [max_rows, 48] (in A_sub_attn)
    uint16_t* d_dsa_scores = nullptr;  // [dsa_m_tile, 8, global_ring] ordered-BF16 (in A_sub_attn)
    int* d_dsa_topk = nullptr;         // [dsa_m_tile, 8, dsa_topk] (in A_sub_attn)
    // Contiguous conv states + backup + MTP hist buffers for 5-us exact tf_ink2_conv_rewind rollback!
    float* d_conv_state_buf = nullptr;
    float* d_conv_bak_buf = nullptr;
    float* d_conv_hist_buf = nullptr;
    size_t conv_state_bytes = 0;
    int conv_hist_cap_rows = MTP_BLOCK;
    void* d_rewind_sites = nullptr;
    float* d_conv_k[kNumLayers] = {};
    float* d_conv_v[kNumLayers] = {};
    float* d_conv_a[kNumLayers] = {};
    float* d_conv_m[kNumLayers] = {};
    float* d_conv_k_hist[kNumLayers] = {};
    float* d_conv_v_hist[kNumLayers] = {};
    float* d_conv_a_hist[kNumLayers] = {};
    float* d_conv_m_hist[kNumLayers] = {};

    // MTP KV cache (4 SWA layers ring=1024, 1 Global layer L2 ring=global_ring)
    uint16_t* d_mtp_kc[MTP_LAYERS] = {};
    uint16_t* d_mtp_vc[MTP_LAYERS] = {};
    uint16_t* d_mtp_newest_f = nullptr; // [H] BF16 (f_rnn for markov head)
    int mtp_pos = 0;

    // 100% Bit-Exact Multi-Turn Prompt-End Checkpoint Ring Buffer (slot 0 only, pageable aligned host RAM, 0 pinned RAM, 0 VRAM!).
    // Snapshots slot 0's fixed-size non-global state (40 SWA KV, 48 sconv, MTP 5L KV/f_rnn, dsa_prefix_blks_done)
    // right after prompt prefill so subsequent turns whose chat template strips prior `<think>...</think>` restore
    // in ~6 ms instead of re-prefilling the entire 100K-1M context!
    // Cap=2 (1 pinned user-turn boundary + 1 rolling tool-loop boundary) keeps host RAM <= ~0.4 GiB/bank.
    static constexpr int kPromptCkptCap  = 2;
    static constexpr int kMaxPinnedCkpts = 1;
    static constexpr int kNumSwaLayers   = 40;
    struct PromptCheckpoint {
        bool valid = false;
        bool pinned = false;                // Pinned user-turn boundary (immune to tool-loop LRU eviction!)
        int pos = 0;
        int mtp_pos = 0;
        int dsa_prefix_blks_done[8] = {};
        uint64_t seq = 0;
        std::vector<int> tokens;
        std::vector<ImageSpanMeta> img_spans;
        uint16_t* h_swa_kv = nullptr;       // [40, 2, KV_HEADS, SWA_WIN, HEAD_DIM] pageable aligned host (~160 MiB)
        float*    h_conv_state = nullptr;   // [conv_slot_bytes / 4] pageable aligned host (~6.2 MiB)
        uint16_t* h_mtp_swa_kv = nullptr;   // [4, 2, SWA_WIN + MTP_BLOCK, KV_HEADS, HEAD_DIM] pageable aligned host (~16.1 MiB)
        uint16_t* h_mtp_glob_kv = nullptr;  // [2, kMtpShadowGlobalWin + MTP_BLOCK, KV_HEADS, HEAD_DIM] (~16.0 MiB, ShadowKV only)
        uint16_t* h_mtp_newest_f = nullptr; // [H] pageable aligned host (~9 KiB)
    };
    PromptCheckpoint prompt_ckpts[kPromptCkptCap];
    uint64_t prompt_ckpt_seq = 0;

    // Asymmetric 2-Bank KV Isolation (Bank 0 = 1M ShadowKV main session, Bank 1 = 32K pure-VRAM scratch side-calls).
    // `standby_bank` holds whichever bank is NOT currently active; `switch_kv_bank()` swaps pointers in <10 us (0 copies!).
    struct KvSessionBank {
        bool allocated = false;
        bool shadow_kv_active = false;
        int global_ring = 0;
        int kv_init_ring = 0;
        int max_context_limit = 0;
        int dsa_max_blks = 0;
        size_t glob_slot_elems = 0;
        size_t glob_slot_sf_elems = 0;
        size_t dsa_idx_k_slot_elems = 0;
        size_t dsa_slot_sum_elems = 0;
        size_t global_kv_bytes = 0;

        uint16_t* d_kc[kNumLayers] = {};
        uint16_t* d_vc[kNumLayers] = {};
        __nv_fp8_e4m3* d_kc_fp8[8] = {};
        half* d_kc_sf[8] = {};
        __nv_fp8_e4m3* d_vc_fp8[8] = {};
        half* d_vc_sf[8] = {};
        __nv_fp8_e4m3* d_dsa_idx_k[8] = {};
        half* d_dsa_idx_ks[8] = {};
        float* d_dsa_ksum[8] = {};
        float* d_dsa_vsum[8] = {};

        float* d_conv_state_buf = nullptr;
        void* d_rewind_sites = nullptr;
        float* d_conv_k[kNumLayers] = {};
        float* d_conv_v[kNumLayers] = {};
        float* d_conv_a[kNumLayers] = {};
        float* d_conv_m[kNumLayers] = {};

        uint16_t* d_mtp_kc[MTP_LAYERS] = {};
        uint16_t* d_mtp_vc[MTP_LAYERS] = {};
        uint16_t* d_mtp_newest_f = nullptr;

        int cur_pos = 0;
        int mtp_pos = 0;
        int slot_pos0 = 0;
        int dsa_prefix_blks_done[8] = {};
        float slot_last_p_loop0 = 0.0f;
        uint8_t slot_last_loop_action0 = 0;
        uint8_t slot_stochastic_halt0 = 0; // 0=inherit cfg.loop_b5_stochastic, 1=det, 2=stoch
        PromptCheckpoint prompt_ckpts[kPromptCkptCap];
        uint64_t prompt_ckpt_seq = 0;
        SuffixDraftIndex suffix_index;
        SuffixDraftPolicy suffix_policy;
        ShadowKvManager shadow_kv;
    };
    KvSessionBank standby_bank;
    int active_kv_bank = 0;
    int scratch_context_limit = 0;

    // Elastic Bank-1 Subagent Pool (0..K_max on-demand FP8+DSA+SWA slots sharing elastic_bank1_total_context budget).
    // Holds 0.00 GiB VRAM at idle; scales 0 -> 1 -> ... -> 8 on demand, grows per-slot rings by 2x, evicts cold
    // VRAM expert chunks as needed, and reclaims back to 0 + promote_vram_chunks when idle!
    struct ElasticBank1Slot {
        bool allocated = false;
        int ring = 0;
        int dsa_max_blks = 0;
        int pos = 0;
        int dsa_blks_done[8] = {};
        float last_p_loop = 0.0f;
        uint8_t last_loop_action = 0;
        uint8_t stochastic_halt = 0; // 0=inherit cfg.loop_b5_stochastic, 1=det, 2=stoch
        uint16_t* d_swa_slab = nullptr;       // [40, 2, KV_HEADS, SWA_RING, HEAD_DIM] BF16 (320 MiB/slot)
        size_t swa_bytes = 0;
        __nv_fp8_e4m3* d_kc_fp8[8] = {};
        half*          d_kc_sf[8] = {};
        __nv_fp8_e4m3* d_vc_fp8[8] = {};
        half*          d_vc_sf[8] = {};
        __nv_fp8_e4m3* d_dsa_idx_k[8] = {};
        half*          d_dsa_idx_ks[8] = {};
        float*         d_dsa_ksum[8] = {};
        float*         d_dsa_vsum[8] = {};
        size_t global_bytes = 0;
    };

    struct ElasticBank1Pool {
        static constexpr int kNumLocalLayers = 40;
        bool enabled = false;
        int max_slots = 0;
        int total_context = 524288;
        int init_ring = 8192;

        float* d_conv_state_buf = nullptr;
        float* d_conv_bak_buf = nullptr;
        void*  d_rewind_sites = nullptr;
        size_t conv_bytes = 0;
        float* d_conv_k[kNumLayers] = {};
        float* d_conv_v[kNumLayers] = {};
        float* d_conv_a[kNumLayers] = {};
        float* d_conv_m[kNumLayers] = {};

        ElasticSlotSwaDesc*    d_swa_descs = nullptr;   // [40 * kMaxSlotsCap] fixed device table
        ElasticSlotGlobalDesc* d_glob_descs = nullptr;  // [8  * kMaxSlotsCap] fixed device table
        int local_layer_idx[kNumLayers] = {};
        ElasticBank1Slot slots[kMaxSlotsCap];

        uint64_t stat_scale_ups = 0;
        uint64_t stat_scale_downs = 0;
        uint64_t stat_slot_grows = 0;
        uint64_t stat_vram_evicted_bytes = 0;
        uint64_t stat_vram_promoted_bytes = 0;

        int allocated_slots_count() const {
            int n = 0;
            for (int s = 0; s < max_slots; ++s) if (slots[s].allocated) ++n;
            return n;
        }
        int total_ring_tokens() const {
            int tot = 0;
            for (int s = 0; s < max_slots; ++s) if (slots[s].allocated) tot += slots[s].ring;
            return tot;
        }
        int max_allocated_ring() const {
            int mx = 0;
            for (int s = 0; s < max_slots; ++s) if (slots[s].allocated && slots[s].ring > mx) mx = slots[s].ring;
            return mx;
        }
        size_t total_vram_bytes() const {
            size_t tot = conv_bytes + (d_conv_bak_buf ? conv_bytes : 0ull);
            for (int s = 0; s < max_slots; ++s) {
                if (slots[s].allocated) tot += slots[s].swa_bytes + slots[s].global_bytes;
            }
            return tot;
        }
    };

    struct Bank0SavedState {
        bool saved = false;
        bool shadow_kv_active = false;
        int num_slots = 1;
        int max_context_limit = 0;
        float* d_conv_state_buf = nullptr;
        float* d_conv_bak_buf = nullptr;
        void*  d_rewind_sites = nullptr;
        size_t conv_state_bytes = 0;
        float* d_conv_k[kNumLayers] = {};
        float* d_conv_v[kNumLayers] = {};
        float* d_conv_a[kNumLayers] = {};
        float* d_conv_m[kNumLayers] = {};
        int cur_pos = 0;
        int slot_pos0 = 0;
        int dsa_prefix_blks_done[8] = {};
        float slot_last_p_loop0 = 0.0f;
        uint8_t slot_last_loop_action0 = 0;
        uint8_t slot_stochastic_halt0 = 0; // 0=inherit cfg.loop_b5_stochastic, 1=det, 2=stoch
    };

    ElasticBank1Pool elastic_b1;
    Bank0SavedState bank0_saved;
    bool elastic_bank1_active = false;

    bool has_scratch_bank() const { return standby_bank.allocated; }
    bool has_elastic_bank1() const { return elastic_b1.enabled; }
    bool bank_shadow_kv_active(int bank) const {
        if (elastic_b1.enabled) {
            if (bank == 1) return false;
            return (active_kv_bank == 0) ? shadow_kv_active : bank0_saved.shadow_kv_active;
        }
        return (bank == active_kv_bank || !standby_bank.allocated) ? shadow_kv_active : standby_bank.shadow_kv_active;
    }
    int main_max_context_limit() const {
        if (elastic_b1.enabled) {
            return (active_kv_bank == 0) ? max_context_limit : bank0_saved.max_context_limit;
        }
        return (active_kv_bank == 0 || !standby_bank.allocated) ? max_context_limit : standby_bank.max_context_limit;
    }
    int bank_slot_pos0(int bank) const {
        if (elastic_b1.enabled) {
            if (bank == 0) return (active_kv_bank == 0) ? slot_pos[0] : bank0_saved.slot_pos0;
            return (active_kv_bank == 1) ? slot_pos[0] : elastic_b1.slots[0].pos;
        }
        return (bank == active_kv_bank || !standby_bank.allocated) ? slot_pos[0] : standby_bank.slot_pos0;
    }
    int bank_mtp_pos(int bank) const {
        if (elastic_b1.enabled) {
            return (bank == 0) ? mtp_pos : 0;
        }
        return (bank == active_kv_bank || !standby_bank.allocated) ? mtp_pos : standby_bank.mtp_pos;
    }

    // Runtime state (slot_pos[0] mirrors cur_pos; slot_dsa_blks_done[0] mirrors dsa_prefix_blks_done)
    int num_slots = 1;
    int cur_pos = 0;
    int slot_pos[kMaxSlotsCap] = {};
    int slot_dsa_blks_done[kMaxSlotsCap][8] = {};
    size_t swa_slot_elems = 0;
    size_t glob_slot_elems = 0;
    size_t glob_slot_sf_elems = 0;
    size_t dsa_idx_k_slot_elems = 0;
    size_t dsa_slot_sum_elems = 0;
    size_t conv_slot_bytes = 0;
    StepProfile prof;
    EventProfile ev_prof;
    bool ev_prof_init = false;
    cudaEvent_t ev_step_e0 = nullptr, ev_step_e1 = nullptr;
    cudaEvent_t ev_step_u0 = nullptr, ev_step_u1 = nullptr;
    cudaEvent_t ev_mtp_a0 = nullptr, ev_mtp_a1 = nullptr;
    cudaEvent_t ev_mtp_d0 = nullptr, ev_mtp_d1 = nullptr;
    cudaEvent_t ev_l[kNumLayers][10] = {};
    float slot_last_p_loop[kMaxSlotsCap] = {};
    uint8_t slot_last_loop_action[kMaxSlotsCap] = {};
    // Per-token exact on-policy telemetry populated by B=1 decode_step_mtp_sampled / decode_step_suffix_sampled:
    std::vector<float> last_step_logprobs;
    std::vector<float> last_step_p_loops;
    std::vector<uint8_t> last_step_loop_actions;
    uint8_t slot_stochastic_halt[kMaxSlotsCap] = {}; // 0=inherit, 1=force det, 2=force stoch
    inline bool slot_is_stochastic(int sl) const {
        if (sl >= 0 && sl < kMaxSlotsCap) {
            const uint8_t m = slot_stochastic_halt[sl];
            if (m == 2u) return true;
            if (m == 1u) return false;
        }
        return cfg.loop_b5_stochastic;
    }
    uint64_t loop_b5_stat_t1 = 0;
    uint64_t loop_b5_stat_t2 = 0;
    uint64_t loop_b5_stat_p2_rows_saved = 0;
    SpecStats spec_stats;
    SuffixDraftIndex suffix_index;
    SuffixDraftPolicy suffix_policy;
    std::vector<SuffixDraftIndex> slot_suffix_indices;   // Allocated ONLY when num_slots > 1 && batch_suffix_draft!
    std::vector<SuffixDraftPolicy> slot_suffix_policies; // Allocated ONLY when num_slots > 1 && batch_suffix_draft!
    H1StepState h1_state;
    DsaDumpConfig dsa_dump;
    SharedExpertsState shared_experts;
    SharedDumpConfig shared_dump;
    LoopProbeConfig loop_probe;

    // Transient host-staged multimodal image spans spliced into `d_p` during prefill (0 persistent VRAM!).
    std::vector<PendingImageSpan> pending_img_spans;
    int pending_img_slot = 0;
    void set_pending_img_spans(std::vector<PendingImageSpan> spans, int target_slot = 0) {
        pending_img_spans = std::move(spans);
        pending_img_slot = target_slot;
    }
    void clear_pending_img_spans() {
        pending_img_spans.clear();
        pending_img_slot = 0;
    }

    // Workspace buffers (disjoint Attention / MoE / MTP-absorb scratch aliased onto d_shared_arena!)
    uint8_t* d_shared_arena = nullptr;
    uint16_t* d_embed_gather = nullptr; // [max_rows, H] (aliased at d_shared_arena[0], pre-L0 / MTP-draft only)
    int* d_iota_ids = nullptr;          // [max_rows] = 0..max_rows-1
    uint16_t* d_p = nullptr;            // [max_rows, H]
    uint16_t* d_blocks = nullptr;       // [8, max_rows, H]
    float* d_block_rrs = nullptr;       // [8, max_rows] FP32 cached inverse RMS for committed AttnRes blocks
    float* d_partial = nullptr;         // [max_rows, H]
    uint16_t* d_ar_out = nullptr;       // [3, max_rows, H] (in Overlay A A_keep, dead during MoE Overlay B!)
    uint16_t* d_qkvrg_out = nullptr;    // [max_rows, 15104] fused attention projection buffer
    uint16_t* d_q_raw = nullptr;        // [max_rows, Q_DIM]
    uint16_t* d_k_raw = nullptr;        // [max_rows, KV_DIM]
    uint16_t* d_v_raw = nullptr;        // [max_rows, KV_DIM]
    uint16_t* d_k_conv = nullptr;       // [max_rows, KV_DIM]
    uint16_t* d_v_conv = nullptr;       // [max_rows, KV_DIM]
    float* d_k_dyn = nullptr;           // [max_rows, 32]
    float* d_v_dyn = nullptr;           // [max_rows, 32]
    uint16_t* d_rel_raw = nullptr;      // [max_rows, REL_DIM]
    uint16_t* d_sink = nullptr;         // [max_rows, Q_HEADS]
    uint16_t* d_gate = nullptr;         // [max_rows, Q_DIM]
    uint16_t* d_q_prep = nullptr;       // [max_rows, Q_DIM]
    uint16_t* d_rel_prep = nullptr;     // [max_rows, REL_DIM]
    uint16_t* d_rel_tab = nullptr;      // [rel_tab_max_rows * Q_HEADS, REL_EXTENT] (compact 1.5 MiB when kv_fp8!)
    int rel_tab_max_rows = 0;           // max(16, num_slots) when kv_fp8, else max_batch_rows
    float* d_part_o = nullptr;
    float2* d_part_ml = nullptr;
    size_t max_attn_chunks = 0;
    uint16_t* d_att_out = nullptr;      // [max_rows, Q_DIM]
    uint16_t* d_attn_dense = nullptr;   // [max_rows, H]
    uint16_t* d_mlp_normed = nullptr;
    uint16_t* d_mlp_normed_sep = nullptr; // non-aliased dedicated buffer when shared_experts or shared_dump active   // [max_rows, H]
    float* d_steer_vecs = nullptr;        // [kNumLayers, H] FP32 unit steering vectors (884 KB)
    float* d_steer_scales = nullptr;      // [kNumLayers] FP32 per-layer runtime scale (CUDA-graph safe!)
    int* d_steer_mode = nullptr;          // [1] runtime mode (0=ReLU ablate, 1=full ablate, 2=additive)
    bool steer_loaded = false;
    float* d_router_scores = nullptr;   // [max_rows, 384]
    int* d_pick = nullptr;              // [max_rows * 8]
    float* d_wts = nullptr;             // [max_rows * 8]
    half* d_ex_x0 = nullptr;            // [max_rows * 8, H]
    half* d_ex_x1 = nullptr;            // [max_rows * 8, H]
    half* d_ex_xd = nullptr;            // [max_rows * 8, Inter]
    float* d_ex_z = nullptr;            // decode-only gu split-K buffer (9.4 MB)
    float* d_ex_z_down = nullptr;       // decode-only down split-K buffer (9.4 MB, enables full VRAM/RAM overlap!)
    float* d_ex_y = nullptr;            // [max_rows * 8 * H]
    float* d_mlp_out_f32 = nullptr;     // [max_rows, H]
    uint16_t* d_taps = nullptr;         // [mtp_tap_cap, 8, H] BF16 (72 MiB @ 1024 tail rows for all 6 MTP channels!)
    float* d_taps_g2_f32 = nullptr;     // [mtp_g2_cap, H] FP32 (54 MiB @ 3072 earlier rows: on-the-fly L2 tap sum -> 8192-row MTP prefill!)
    int mtp_tap_cap = 0;
    int mtp_g2_cap = 0;
    float* d_logits = nullptr;          // [MTP_BLOCK, UNPADDED_VOCAB]
    float* d_top1_val = nullptr;        // [MTP_BLOCK]
    int* d_top1_id = nullptr;           // [MTP_BLOCK]
    float* d_vocab_blk_val = nullptr;   // [512] partial block maxes for fused Markov vocab & multi-block Step 3 top1
    float* d_vocab_blk_val2 = nullptr;  // [512] partial block second-maxes for Markov confidence margin!
    int* d_vocab_blk_id = nullptr;      // [512] partial block argmaxes
    uint16_t* d_dequant_tmp = nullptr;  // [15104, H] for NF12 prefill GEMM (inside d_shared_arena)
    __nv_fp8_e4m3* d_x_fp8 = nullptr;   // [max_rows, Q_DIM] for native Blackwell cublasLt FP8/MXFP8 prefill GEMM (inside d_shared_arena)
    float* d_x_fp8_s = nullptr;         // [max_rows] per-token FP8 activation scales (inside d_shared_arena)
    uint8_t* d_x_mxfp8_s = nullptr;     // swizzled 128x4 UE8M0 activation scales for MXFP8 prefill (inside d_shared_arena)
    void* d_lt_ws = nullptr;            // 32 MiB cublasLt workspace (inside d_shared_arena)
    int* d_rpos = nullptr;
    int* d_rseg = nullptr;
    int* d_rslot = nullptr;
    void* d_segs = nullptr;
    void* d_global_segs = nullptr;
    int4* d_conv_segs = nullptr;
    int2* d_tiles = nullptr;
    SlotSampleParams* d_sample_params = nullptr;
    float* d_sample_logprob = nullptr;
    SampleFastScratch* d_sample_scratch = nullptr;
    int* d_mtp_verify_drafts = nullptr;
    MtpVerifyRowOut* d_mtp_verify_out = nullptr;
    BatchVerifyRowOut* d_batch_verify_out = nullptr;
    int4* d_conv_rewind_reqs = nullptr;
    float* d_mtp_draft_q = nullptr;             // [MTP_BLOCK, mtp_draft_q_v] normalized stochastic q_draft probs (~1 MiB)
    float* d_mtp_draft_q_tok = nullptr;         // [MTP_BLOCK] q_draft(draft_s) for exact min(1, p/q) verification
    SlotSampleParams* d_mtp_draft_params = nullptr;
    SlotSampleParams* h_mtp_draft_params_pin = nullptr;
    int mtp_draft_q_v = 0;
    unsigned int* d_qkpv_counts = nullptr;
    unsigned int* d_mtp_qkpv_counts = nullptr;

    // Pinned host staging buffers (eliminates per-step malloc + synchronous pageable cudaMemcpyAsync!)
    uint16_t* h_emb_pin = nullptr;      // [max_rows, H]
    int* h_rpos_pin = nullptr;          // [max_rows]
    int* h_rseg_pin = nullptr;          // [max_rows]
    int* h_rslot_pin = nullptr;         // [max_rows]
    void* h_seg_pin = nullptr;          // [max_swa_segs] InkSeg
    void* h_global_segs_pin = nullptr;  // [max_swa_segs] InkSeg (global BF16 slot offsets)
    int4* h_conv_segs_pin = nullptr;    // [kMaxSlotsCap] {row0, n_rows, slot_id, pos0}
    int2* h_tiles_pin = nullptr;        // [max_tiles]
    int* h_greedy_pin = nullptr;        // [MTP_BLOCK]
    SlotSampleParams* h_sample_params_pin = nullptr; // [kMaxSlotsCap]
    float* h_sample_logprob_pin = nullptr;           // [kMaxSlotsCap]
    int* h_mtp_verify_drafts_pin = nullptr;          // [MTP_BLOCK]
    MtpVerifyRowOut* h_mtp_verify_out_pin = nullptr; // [MTP_BLOCK]
    BatchVerifyRowOut* h_batch_verify_out_pin = nullptr; // [MTP_BLOCK] (only when num_slots > 1 && batch_suffix_draft)
    int4* h_conv_rewind_reqs_pin = nullptr;          // [kMaxSlotsCap] (only when num_slots > 1 && batch_suffix_draft)
    int* h_mtp_walk_pin = nullptr;      // [MTP_BLOCK]
    float* h_mtp_margin_pin = nullptr;  // [MTP_BLOCK] (top1 - top2 logit margin per Markov draft step!)
    int* h_mtp_pos_pin = nullptr;       // [4] pinned {pos0, kv_len, swa_lo, hi} for full 5-layer MTP CUDA Graph!
    // Tiny lookahead scratch (86 KB total, decode rows <= 8 only!)
    uint16_t* d_la_normed = nullptr;    // [MTP_BLOCK, H]
    float* d_la_scores = nullptr;       // [MTP_BLOCK, 384]
    int* d_la_pick = nullptr;           // [MTP_BLOCK * 8]
    float* d_la_wts = nullptr;          // [MTP_BLOCK * 8]
    int* h_la_pick_pin = nullptr;       // pinned [MTP_BLOCK * 8]

    // MTP scratch buffers (Block-8)
    uint16_t* d_mtp_fused = nullptr;    // [6, max_rows, H]
    uint16_t* d_mtp_ctx_kv = nullptr;   // [max_rows, 3*KV_DIM] (actually [max_rows, Q_DIM+2*KV_DIM])
    uint16_t* d_mtp_resid = nullptr;    // [MTP_BLOCK, H]
    uint16_t* d_mtp_x = nullptr;        // [MTP_BLOCK, H]
    uint16_t* d_mtp_qkv = nullptr;      // [MTP_BLOCK, Q_DIM + 2*KV_DIM]
    uint16_t* d_mtp_q = nullptr;        // [MTP_BLOCK, Q_DIM]
    uint16_t* d_mtp_att = nullptr;      // [MTP_BLOCK, Q_DIM]
    float* d_mtp_y = nullptr;           // [MTP_BLOCK, H]
    uint16_t* d_mtp_gu = nullptr;       // [MTP_BLOCK, 2 * MTP_INTER]
    uint16_t* d_mtp_act = nullptr;      // [MTP_BLOCK, MTP_INTER]
    float* d_mtp_po = nullptr;
    float* d_mtp_pml = nullptr;
    float* d_mtp_rnn_ctx = nullptr;     // [7, 768]
    uint16_t* d_mtp_rnn_state = nullptr;// [256]
    uint16_t* d_mtp_latent = nullptr;   // [256] (in d_shared_arena Overlay D)
    uint16_t* d_mtp_base = nullptr;     // [MTP_BLOCK, UNPADDED_VOCAB] BF16 (in d_shared_arena Overlay D)
    int* d_mtp_walk = nullptr;          // [8]
    float* d_mtp_margin = nullptr;      // [8] (top1 - top2 logit margin per Markov draft step!)
    int* d_mtp_pos = nullptr;           // [4] device {pos0, kv_len, swa_lo, hi} for full 5-layer MTP CUDA Graph!

    int eff_mtp_vocab_cut() const {
        if (mtp.hot_vocab_size > 0) return mtp.hot_vocab_size;
        if (cfg.mtp_vocab_cut <= 0 || cfg.mtp_vocab_cut >= UNPADDED_VOCAB) return UNPADDED_VOCAB;
        int aligned = ((cfg.mtp_vocab_cut + 127) / 128) * 128;
        return (aligned > 0 && aligned < UNPADDED_VOCAB) ? aligned : UNPADDED_VOCAB;
    }

    size_t layer_swa_slot_elems(int l) const {
        const int r = (l >= 0 && l < kNumLayers && layer_swa_ring[l] > 0) ? layer_swa_ring[l] : SWA_RING;
        return static_cast<size_t>(KV_HEADS) * static_cast<size_t>(r) * HEAD_DIM;
    }

    int b5_max_rows_cap() const {
        if (elastic_bank1_active) {
            return std::min(cfg.max_batch_rows, std::max(SWA_WIN, SWA_RING - SWA_WIN));
        }
        const int r = (layer_swa_ring[LoopB5State::kLStart] > 0) ? layer_swa_ring[LoopB5State::kLStart] : SWA_RING;
        const int ring_safe = std::max(SWA_WIN, r - SWA_WIN);
        return std::min(cfg.max_batch_rows, ring_safe);
    }

    ~InklingEngine();

    void init(const EngineConfig& config);
    void reset_state();
    void reset_all_banks();
    void alloc_scratch_kv_bank(int scratch_ctx);
    void free_scratch_kv_bank();
    void init_elastic_bank1_pool();
    void free_elastic_bank1_pool();
    void sync_elastic_bank1_descs();
    size_t estimate_elastic_slot_global_bytes(int ring_cap) const;
    void elastic_bank1_ensure_conv();
    void elastic_bank1_free_conv();
    size_t elastic_bank1_alloc_slot(int slot, int min_ring = 0, size_t* out_evicted = nullptr);
    size_t elastic_bank1_grow_slot(int slot, int needed_pos, size_t* out_evicted = nullptr);
    void ensure_elastic_slot_capacity(int slot, int needed_pos);
    size_t elastic_bank1_free_slot(int slot, bool promote_vram = false, size_t* out_promoted = nullptr);
    size_t elastic_bank1_reclaim_all(int* out_freed_slots = nullptr, size_t* out_promoted = nullptr);
    void clear_bank1_graph_caches();
    void swap_live_with_standby();
    void switch_kv_bank(int bank);
    void clear_prompt_checkpoints();
    void free_prompt_checkpoints();
    void save_prompt_checkpoint(
        const std::vector<int>& tokens,
        const std::vector<ImageSpanMeta>& img_spans = {},
        bool pin_boundary = false);
    int  find_best_prompt_checkpoint(
        const std::vector<int>& prompt,
        const std::vector<ImageSpanMeta>& img_spans = {}) const;
    int  find_best_prompt_checkpoint_in_bank(
        int bank,
        const std::vector<int>& prompt,
        const std::vector<ImageSpanMeta>& img_spans = {}) const;
    void restore_prompt_checkpoint(int idx);
    // 100% Bit-Exact Bank-0 NVMe KV Cache Persistence (~2-3s save/load @ 500K on Gen5 NVMe, 0 page-cache bloat!)
    uint64_t kv_disk_fingerprint() const;
    uint64_t model_disk_fingerprint() const;
    uint64_t adapter_disk_fingerprint() const;
    bool save_bank0_kv_cache(
        const std::string& path,
        const std::vector<int>& tokens,
        const std::vector<ImageSpanMeta>& img_spans,
        size_t* out_bytes = nullptr,
        double* out_ms = nullptr);
    bool load_bank0_kv_cache(
        const std::string& path,
        std::vector<int>& out_tokens,
        std::vector<ImageSpanMeta>& out_img_spans,
        size_t* out_bytes = nullptr,
        double* out_ms = nullptr);
    // Compacted Bank-1 Subagent Slot KV Disk Persistence (saves only [0..pos) + trailing SWA + conv, atomic rename!)
    bool save_slot_kv_cache(
        int slot,
        const std::string& path,
        const std::vector<int>& tokens,
        size_t* out_bytes = nullptr,
        double* out_ms = nullptr);
    bool load_slot_kv_cache(
        int slot,
        const std::string& path,
        int min_ring,
        std::vector<int>& out_tokens,
        size_t* out_bytes = nullptr,
        double* out_ms = nullptr,
        std::string* out_err = nullptr,
        bool* out_stale = nullptr);
    void clear_graph_caches();
    int next_kv_tier(int needed_pos) const;
    size_t estimate_global_kv_bytes(int ring_cap) const;
    size_t compute_shared_arena_bytes(int ring_cap, int& out_dsa_m_tile, size_t& out_max_attn_chunks) const;
    void alloc_global_kv_buffers(int ring_cap);
    void free_global_kv_buffers();
    void alloc_shared_arena(int ring_cap);
    // Dynamic lossless Global KV ring growth (0 ns fast path when needed_pos <= global_ring).
    // Evicts cold VRAM expert chunks via expert_store.evict_vram_bytes(), preserves [0..slot_pos[s]) bit-for-bit,
    // resizes Arena v4 if needed, and invalidates CUDA Graph caches cleanly.
    void ensure_kv_capacity(int needed_pos);
    // Shrink Global KV ring back to kv_init_ring when idle/reset and reclaim VRAM experts back up to baseline!
    bool maybe_shrink_kv_to_init();
    // Hot-reload L0..47 LoRA + router + AttnRes query safetensors adapter in-place (CUDA-graph safe!).
    // Passing an empty path cleanly resets all LoRA scales to 0 and restores pristine host base routers & AttnRes queries.
    void reload_adapter(const std::string& adapter_path);

    // Run `rows` tokens through all 48 layers; returns greedy next token(s) in `out_tokens` (length 1 if !all_logits else rows).
    // If `out_logits_last` is non-null, copies final row's UNPADDED_VOCAB logits to host.
    // If `out_logits_all` is non-null, copies all `out_greedy.size()` softcapped rows to host.
    void forward_chunk(
        const int* host_tokens,
        int rows,
        bool all_logits,
        bool capture_taps,
        std::vector<int>& out_greedy,
        float* out_logits_last = nullptr,
        bool capture_conv_hist = false,
        bool allow_h1 = false,
        float* out_logits_all = nullptr
    );

    // Prefill arbitrary length prompt in chunks of `cfg.max_batch_rows`
    int prefill(const std::vector<int>& prompt_tokens, float* out_logits_last = nullptr);
    // Continue prefill from existing cur_pos without resetting KV/conv state (100% exact multi-turn prefix cache!)
    int prefill_continue(const std::vector<int>& suffix_tokens, float* out_logits_last = nullptr, bool skip_mtp_absorb = false, bool allow_skip_l47_tail = false);

    // Prefill + dump 8-layer global attention teacher tensors (k_cache, optional v_cache, sampled q_prep/rel_prep/sink/q_in)
    void prefill_and_dump_dsa(const std::vector<int>& prompt_tokens, const std::string& doc_dir,
                              int q_min_pos, int q_stride, int q_tail, bool dump_qin, bool dump_v);

    // Phase-1A Shared-Expert Graft extractor: prefills exact top-8 (incl. B5 Pass 2) and dumps strided (x, y_top8, y_top6_unit)
    void prefill_and_dump_shared(const std::vector<int>& prompt_tokens, const std::string& out_dir,
                                 int stride, bool clear_files);

    // Block-manifold & zero-shot T=2 loop probe helper (single-chunk rows <= max_batch_rows, returns last n_eval full logits)
    void probe_forward_logits(const std::vector<int>& tokens, int n_eval, std::vector<float>& out_logits,
                              std::vector<uint16_t>* out_blocks_9 = nullptr);
    int decode_step(int token_id, float* out_logits = nullptr, uint64_t step_seed = 42ull);

    // Block-8 MTP DSpark absorb + draft + verify (exact lossless greedy parity!)
    void mtp_absorb(int start_pos, int rows);
    void mtp_draft(int anchor_token, int depth, std::vector<int>& drafted_tokens,
                   bool stochastic = false, float temp = 0.0f, float top_p = 1.0f, uint64_t seed = 0);
    // Returns accepted tokens (1..depth+1), updating cur_pos & conv states identically to greedy decode!
    // Stops cleanly right before eos_id or max_emit so cur_pos & conv rewind align for exact multi-turn prefix reuse!
    std::vector<int> decode_step_mtp(int anchor_token, int depth = 7, int eos_id = -1, int max_emit = 1000000);
    // Exact lossless stochastic Block-8 MTP + Suffix-Draft step (temp > 0, arbitrary top_p)!
    std::vector<int> decode_step_mtp_sampled(
        int anchor_token, int depth, float temp, float top_p,
        std::mt19937_64& rng, int eos_id = -1, int max_emit = 1000000);
    // Exact lossless stochastic suffix-draft step (temp > 0, arbitrary top_p): returns empty if no suffix match or policy declines.
    std::vector<int> decode_step_suffix_sampled(
        int anchor_token, int max_drafts, float temp, float top_p,
        std::mt19937_64& rng, int eos_id = -1, int max_emit = 1000000);

    // Option A+ Continuous Multi-Slot API (num_slots in 1..8, M <= 8, 100% LoRA & CUDA-Graph compatible!)
    void reset_slot(int slot);
    // GPU D2D copy of active prefix KV [0..slot_pos[src]) (global FP8/BF16 + DSA + trailing SWA) + 192 conv states!
    void fork_slot(int src_slot, int dst_slot);
    // Incremental continuation prefill into `slot` starting at `slot_pos[slot]` (call reset_slot(slot) first for fresh prompt)
    int prefill_slot(int slot, const std::vector<int>& tokens, float* out_logits = nullptr);
    // Prefill into `slot` (resetting first if !append) with GPU sampling & exact FP32 logprob
    int prefill_slot(int slot, const std::vector<int>& tokens, bool append,
                     float temp, float top_p = 1.0f, uint64_t seed = 42,
                     float* out_logprob = nullptr);
    // Cross-slot batched multi-turn prefill: packs heterogeneous slot prefills/appends up to cfg.max_batch_rows
    // into ONE 48L EXL3 PCIe5 sweep with per-segment SWA & Global FP8/DSA isolation (0 cross-slot bleed!).
    void prefill_slots_batched(
        const std::vector<int>& slots,
        const std::vector<std::vector<int>>& token_lists,
        const std::vector<bool>& appends,
        const std::vector<float>& temps,
        const std::vector<float>& top_ps,
        const std::vector<uint64_t>& seeds,
        std::vector<int>& out_first_toks,
        std::vector<float>& out_lps);
    // Broadcast-sample G independent tokens + exact FP32 logprobs from d_logits[0] right after prefill_slot!
    void sample_last_logits_broadcast(
        int G,
        const std::vector<float>& temps,
        const std::vector<float>& top_ps,
        const std::vector<uint64_t>& seeds,
        uint32_t pos,
        std::vector<int>& out_tokens,
        std::vector<float>& out_logprobs);
    // Continuous batched decode over active slots (1 <= active_slots.size() <= num_slots; arbitrary heterogeneous slot_pos!)
    void decode_step_batch(
        const std::vector<int>& active_slots,
        const std::vector<int>& token_ids,
        const std::vector<float>& temps,
        const std::vector<float>& top_ps,
        const std::vector<uint64_t>& seeds,
        std::vector<int>& out_next_tokens,
        std::vector<float>& out_logprobs);
    void decode_step_batch(const std::vector<BatchStepInput>& reqs, std::vector<BatchStepOutput>& out);
    // B1: Mixed prefill + decode unified 48L sweep across heterogeneous active decode slots & prefill chunks!
    void step_mixed(const std::vector<MixedSegment>& segs, std::vector<MixedStepResult>& out);
    // B3: Multi-slot (B>1) lossless suffix copy-draft speculative decoding with exact target logprobs & B5 halt state!
    void decode_step_batch_spec(
        const std::vector<BatchSpecSlotInput>& reqs,
        int eos_id,
        std::vector<BatchSpecSlotOutput>& out);

    // Cooperative external VRAM hot-swap (e.g. on-demand GPU embedding server):
    // Ensures at least `target_free_bytes` of GPU VRAM is free by evicting cold expert chunks
    // (preserving Bank 0/1 KV caches 100%), then reclaims them cleanly once external GPU user exits!
    size_t evict_vram_for_external(size_t target_free_bytes, size_t* out_free_vram = nullptr);
    size_t reclaim_vram_from_external(size_t* out_free_vram = nullptr);
    size_t evict_vram_chunks(size_t needed_bytes, size_t* out_free_vram = nullptr);
    size_t promote_vram_chunks(size_t budget_bytes, size_t* out_free_vram = nullptr);
    void set_steer(float scale, int l0, int l1, int mode);

private:
    void forward_chunk_impl(
        const int* host_tokens,
        int rows,
        int n_batch_segs,
        const int* seg_slots,
        const int* seg_pos0,
        const int* seg_nrows,
        bool all_logits,
        bool capture_taps,
        bool gpu_sample,
        const SlotSampleParams* sample_params,
        std::vector<int>& out_tokens,
        std::vector<float>* out_logprobs,
        float* out_logits_last,
        bool capture_conv_hist,
        int n_sample_rows = 0,
        const int* sample_row_indices = nullptr,
        bool skip_logits = false,
        bool allow_h1 = false,
        float* out_logits_all = nullptr,
        const int* mtp_verify_drafts = nullptr,
        MtpVerifyRowOut* out_mtp_verify = nullptr,
        bool mtp_verify_use_q = false,
        bool skip_l47_tail = false,
        int super_sub_chunk = 0,
        const uint8_t* seg_is_decode = nullptr,
        const uint64_t* seg_seeds = nullptr,
        BatchVerifyRowOut* out_batch_verify = nullptr
    );
    void load_dense_weights();
    void setup_l2_prefetch();
    void l2_prefetch_front_begin(int l, cudaStream_t st);
    void l2_prefetch_post_begin(int l, cudaStream_t st);
    void l2_prefetch_end(int l, bool is_front, cudaStream_t st);
    void load_mtp_weights();
    void load_dsa_weights();
    void load_shared_experts();
    void load_steer_vectors();
    void alloc_workspace();
    void ensure_lookahead_buffers();
    void prewarm_cublas();
    void make_linear(const uint16_t* h_bf16, int N, int K, DenseFormat fmt, LinearWeight& out);
    void linear_forward(const LinearWeight& w, const uint16_t* d_x, int M, void* d_y, bool out_f32, cudaStream_t st);
    void fp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, int M, uint16_t* d_y, cudaStream_t st);
    void mxfp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, const uint8_t* x_sf, int M, uint16_t* d_y, cudaStream_t st);
    void backup_conv_states();
};

}  // namespace inkd
