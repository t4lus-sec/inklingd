#pragma once
// Inkling-2-Small Blackwell sm_120a Native Inference & Hillclimbing Engine (inkd).
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "expert_store.hpp"
#include "safetensors.hpp"

namespace inkd {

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
    uint16_t* d_fbias = nullptr;       // [UNPADDED_VOCAB] BF16 (folded unembed @ hidden_out_b!)
    uint16_t* d_markov_w1 = nullptr;   // [201024, 256] BF16
    uint16_t* d_rnn_proj_w = nullptr;  // [768, 9728] BF16
    uint16_t* d_rnn_proj_b = nullptr;  // [768] BF16
    MtpLayerWeights layers[5];
    size_t vram_bytes = 0;
};

struct EngineConfig {
    std::string model_dir;
    std::string hot_map_path;
    int max_context = 16384;
    int max_batch_rows = 128;          // prefill chunk size (default 128, can hillclimb to 256/512!)
    double vram_expert_gib = 82.0;
    double pinned_ram_gib = 140.0;
    DenseFormat dense_fmt = DenseFormat::BF16;
    DenseFormat mtp_fmt = DenseFormat::BF16;
    bool enable_mtp = false;
    bool overlap_experts = true;
    bool enable_dyn_cache = true;
    bool enable_graphs = true;         // CUDA Graph capture for 48L decode 2a..2f (ds41d Change 106, kills ~800 launches/step!)
    bool fold_fp8 = false;             // Quantize Markov d_fold to FP8 (saves 50MB; default false=exact BF16 vec4 for max MTP acc!)
    float mtp_stop_conf = 0.0f;        // Confidence-gated adaptive verify depth threshold (0=disabled, e.g. 0.25..0.40, 100% lossless!)
    int mtp_min_depth = 2;             // Minimum verified draft tokens when mtp_stop_conf > 0
    int lookahead_max = 0;             // max speculative next-layer RAM experts prefetched during dense+attn (ds41d Ch 18/21/141)
    int lookahead_min_layer = 4;       // start lookahead from layer L (earlier layers have larger attn shift)
    int load_threads = 10;
    bool profile = false;
    std::string dsa_weights_path;      // Gate-2: 8-layer GQA-8 r=32 LSE Lightning Indexer binary weights
    int dsa_topk = 2048;               // Gate-2: per-KV-head top-K far keys (in addition to W_SINK=64 + W_LOCAL=1024)
    float dsa_virt_c = 0.25f;          // Gate-2: 1-virtual-summary-token cumulant offset (< -100 disables)
    bool kv_fp8 = false;               // Gate-2: FP8 E4M3 Global KV cache (4.06 GiB @ 256K vs 8.0 GiB BF16!)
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

    EngineConfig cfg;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_algo_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> layer_graph_cache;
    std::unordered_map<uint64_t, cudaGraphExec_t> final_graph_cache;
    std::unordered_map<int, cudaGraphExec_t> mtp_markov_graph_cache;
    float* d_one_f32 = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t copy_stream2 = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaStream_t pick_stream = nullptr;
    cudaEvent_t pick_ready_ev = nullptr;
    cudaEvent_t pick_d2h_ev = nullptr;
    cudaEvent_t la_ready_ev = nullptr;
    cudaEvent_t la_d2h_ev = nullptr;
    cudaEvent_t stage_gu_ready_ev = nullptr;
    cudaEvent_t stage_ready_ev = nullptr;
    cudaEvent_t down_done_ev = nullptr;
    cudaEvent_t d2h_evict_ev = nullptr;
    cudaEvent_t wave_ready_ev[kMaxPrefillWaves] = {};
    cudaEvent_t wave_aux_ev[kMaxPrefillWaves] = {};

    // Top-level weights
    uint16_t* h_embed = nullptr;       // host-pinned [201024, 4608] BF16 (1.73 GiB -> saves VRAM!)
    uint16_t* d_embed_norm = nullptr;  // [H] BF16
    uint16_t* d_final_norm = nullptr;  // [H] BF16
    float* d_output_query = nullptr;   // [H] F32
    LinearWeight unembed;              // [201024, H] BF16/NF12

    LayerDenseWeights dense[kNumLayers];
    ExpertStore expert_store;
    MtpWeights mtp;

    // KV caches (40 SWA layers ring=2048 BF16, 8 Global layers ring=max_context_aligned64 BF16 or FP8!)
    int global_ring = 0;
    int max_swa_segs = 1;
    uint16_t* d_kc[kNumLayers] = {};
    uint16_t* d_vc[kNumLayers] = {};
    __nv_fp8_e4m3* d_kc_fp8[8] = {};
    half* d_kc_sf[8] = {};
    __nv_fp8_e4m3* d_vc_fp8[8] = {};
    half* d_vc_sf[8] = {};

    // Gate-2: 8-Layer GQA-8 r=32 LSE DSA Lightning Indexer weights + FP8 key cache + arena scratch
    bool dsa_enabled = false;
    int dsa_m_tile = 32;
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

    // Runtime state
    int cur_pos = 0;
    StepProfile prof;
    DsaDumpConfig dsa_dump;

    // Workspace buffers (disjoint Attention / MoE / MTP-absorb scratch aliased onto d_shared_arena!)
    uint8_t* d_shared_arena = nullptr;
    uint16_t* d_embed_gather = nullptr; // [max_rows, H]
    int* d_iota_ids = nullptr;          // [max_rows] = 0..max_rows-1
    uint16_t* d_p = nullptr;            // [max_rows, H]
    uint16_t* d_blocks = nullptr;       // [8, max_rows, H]
    float* d_partial = nullptr;         // [max_rows, H]
    uint16_t* d_ar_out = nullptr;       // [3, max_rows, H]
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
    uint16_t* d_rel_tab = nullptr;      // [max_rows * Q_HEADS, REL_EXTENT]
    float* d_part_o = nullptr;
    float2* d_part_ml = nullptr;
    size_t max_attn_chunks = 0;
    uint16_t* d_att_out = nullptr;      // [max_rows, Q_DIM]
    uint16_t* d_attn_dense = nullptr;   // [max_rows, H]
    uint16_t* d_mlp_normed = nullptr;   // [max_rows, H]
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
    uint16_t* d_taps = nullptr;         // [max_rows, 8, H] (for MTP DSpark!)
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
    void* d_segs = nullptr;
    int2* d_tiles = nullptr;

    // Pinned host staging buffers (eliminates per-step malloc + synchronous pageable cudaMemcpyAsync!)
    uint16_t* h_emb_pin = nullptr;      // [max_rows, H]
    int* h_rpos_pin = nullptr;          // [max_rows]
    int* h_rseg_pin = nullptr;          // [max_rows]
    void* h_seg_pin = nullptr;          // [1] InkSeg
    int2* h_tiles_pin = nullptr;        // [(max_rows * 6 + 63) / 64]
    int* h_greedy_pin = nullptr;        // [MTP_BLOCK]
    int* h_mtp_walk_pin = nullptr;      // [MTP_BLOCK]
    float* h_mtp_margin_pin = nullptr;  // [MTP_BLOCK] (top1 - top2 logit margin per Markov draft step!)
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
    uint16_t* d_mtp_latent = nullptr;   // [256]
    uint16_t* d_mtp_hidden = nullptr;   // [H]
    uint16_t* d_mtp_base = nullptr;     // [MTP_BLOCK, UNPADDED_VOCAB] BF16 (batched unembed for folded phi!)
    int* d_mtp_walk = nullptr;          // [8]
    float* d_mtp_margin = nullptr;      // [8] (top1 - top2 logit margin per Markov draft step!)
    uint16_t* d_unembed_bf16_init = nullptr; // transient BF16 unembed during init for MTP phi folding

    ~InklingEngine();

    void init(const EngineConfig& config);
    void reset_state();

    // Run `rows` tokens through all 48 layers; returns greedy next token(s) in `out_tokens` (length 1 if !all_logits else rows).
    // If `out_logits_last` is non-null, copies final row's UNPADDED_VOCAB logits to host.
    void forward_chunk(
        const int* host_tokens,
        int rows,
        bool all_logits,
        bool capture_taps,
        std::vector<int>& out_greedy,
        float* out_logits_last = nullptr,
        bool capture_conv_hist = false
    );

    // Prefill arbitrary length prompt in chunks of `cfg.max_batch_rows`
    int prefill(const std::vector<int>& prompt_tokens, float* out_logits_last = nullptr);

    // Prefill + dump 8-layer global attention teacher tensors (k_cache, optional v_cache, sampled q_prep/rel_prep/sink/q_in)
    void prefill_and_dump_dsa(const std::vector<int>& prompt_tokens, const std::string& doc_dir,
                              int q_min_pos, int q_stride, int q_tail, bool dump_qin, bool dump_v);

    // Single-token decode step (without MTP)
    int decode_step(int token_id, float* out_logits = nullptr);

    // Block-8 MTP DSpark absorb + draft + verify (exact lossless greedy parity!)
    void mtp_absorb(int start_pos, int rows);
    void mtp_draft(int anchor_token, int depth, std::vector<int>& drafted_tokens);
    // Returns accepted tokens (1..depth+1), updating cur_pos & conv states identically to greedy decode!
    std::vector<int> decode_step_mtp(int anchor_token, int depth = 7);

private:
    void load_dense_weights();
    void load_mtp_weights();
    void load_dsa_weights();
    void alloc_workspace();
    void make_linear(const uint16_t* h_bf16, int N, int K, DenseFormat fmt, LinearWeight& out);
    void linear_forward(const LinearWeight& w, const uint16_t* d_x, int M, void* d_y, bool out_f32, cudaStream_t st);
    void fp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, int M, uint16_t* d_y, cudaStream_t st);
    void mxfp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, const uint8_t* x_sf, int M, uint16_t* d_y, cudaStream_t st);
    void backup_conv_states();
};

}  // namespace inkd
