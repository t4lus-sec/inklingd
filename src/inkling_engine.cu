#include "inkling_engine.hpp"
#include "tf_launchers.hpp"
#include "inkd_kernels.cuh"
#include "inkd_dsa.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#ifdef __linux__
#include <malloc.h>
#endif
#include <stdexcept>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>

namespace inkd {

#define INKD_CUBLAS_CHECK(call)                                                                   \
    do {                                                                                          \
        cublasStatus_t _s = (call);                                                               \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                        \
            throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(_s)) +     \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));         \
        }                                                                                         \
    } while (0)

static bool is_global_layer(int l) { return (l % 6) == 5; }

__global__ void ink_steer_dp_bf16_kernel(
    uint16_t* __restrict__ d_p,
    const float* __restrict__ u_l,
    const float* __restrict__ d_layer_scale,
    const int* __restrict__ d_mode,
    int rows,
    int H
) {
    const float sc = *d_layer_scale;
    if (sc == 0.0f) return;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int mode = *d_mode;
    uint16_t* row = d_p + static_cast<size_t>(r) * H;
    __shared__ float s_dot[8];
    float local_dot = 0.0f;
    if (mode != 2) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float x = __bfloat162float(__ushort_as_bfloat16(row[i]));
            local_dot += x * u_l[i];
        }
        unsigned mask = 0xffffffffu;
        for (int off = 16; off > 0; off >>= 1) local_dot += __shfl_down_sync(mask, local_dot, off);
        if ((threadIdx.x & 31) == 0) s_dot[threadIdx.x >> 5] = local_dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            int nwarps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nwarps; ++w) sum += s_dot[w];
            s_dot[0] = sum;
        }
        __syncthreads();
    }
    const float dot = (mode == 2) ? 1.0f : s_dot[0];
    const float coeff = (mode == 0) ? (dot > 0.0f ? sc * dot : 0.0f) : (sc * dot);
    if (coeff == 0.0f) return;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float x = __bfloat162float(__ushort_as_bfloat16(row[i]));
        row[i] = __bfloat16_as_ushort(__float2bfloat16(x - coeff * u_l[i]));
    }
}

__global__ void ink_zero_conv_slot(const InkRewindSite* __restrict__ sites, int n_sites, int slot) {
    const int s = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sites) return;
    const InkRewindSite rs = sites[s];
    const int total = 3 * rs.C;
    if (c >= total) return;
    rs.state[static_cast<size_t>(slot) * total + c] = 0.0f;
}

__global__ void ink_copy_conv_slot(const InkRewindSite* __restrict__ sites, int n_sites, int src_slot, int dst_slot) {
    const int s = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sites) return;
    const InkRewindSite rs = sites[s];
    const int total = 3 * rs.C;
    if (c >= total) return;
    rs.state[static_cast<size_t>(dst_slot) * total + c] =
        rs.state[static_cast<size_t>(src_slot) * total + c];
}

// Rewind multiple slots' 192 short-conv states in ONE 5-us GPU launch (B3 multi-slot speculative rollback).
// reqs[b] = {slot_id, row0, n_keep, 0}. Properly offsets backup by slot * 3 * C!
__global__ void __launch_bounds__(128) ink_conv_rewind_batched(
    const InkRewindSite* __restrict__ sites,
    const char* __restrict__ backup,
    const char* __restrict__ hist,
    const int4* __restrict__ reqs,
    int n_sites,
    int n_reqs
) {
    const int site_idx = static_cast<int>(blockIdx.y);
    const int req_idx  = static_cast<int>(blockIdx.z);
    if (site_idx >= n_sites || req_idx >= n_reqs) return;
    const InkRewindSite s = sites[site_idx];
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= s.C) return;
    const int4 rq = reqs[req_idx];
    const int slot = rq.x;
    const int row0 = rq.y;
    const int n_keep = rq.z;
    const int C = s.C;
    const float* b = reinterpret_cast<const float*>(backup + s.backup) + static_cast<size_t>(slot) * 3 * C;
    const float* x = reinterpret_cast<const float*>(hist + s.hist) + static_cast<size_t>(row0) * C;
    float* st = s.state + static_cast<size_t>(slot) * 3 * C;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = n_keep - 3 + k;
        st[k * C + c] = (i < 0) ? b[(3 + i) * C + c] : x[static_cast<size_t>(i) * C + c];
    }
}

InklingEngine::~InklingEngine() {
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    if (copy_stream2) cudaStreamSynchronize(copy_stream2);
    if (d2h_stream) cudaStreamSynchronize(d2h_stream);
    if (pick_stream) cudaStreamSynchronize(pick_stream);
    if (l2_prefetch_stream) cudaStreamSynchronize(l2_prefetch_stream);
    if (active_kv_bank != 0 && elastic_b1.enabled) {
        switch_kv_bank(0);
    }
    free_elastic_bank1_pool();
    if (active_kv_bank != 0 && standby_bank.allocated) {
        swap_live_with_standby();
        active_kv_bank = 0;
    }
    free_scratch_kv_bank();
    free_prompt_checkpoints();
    clear_graph_caches();
    shadow_kv.free_all();
    if (d_mtp_pos) cudaFree(d_mtp_pos);
    if (h_mtp_pos_pin) cudaFreeHost(h_mtp_pos_pin);
    if (d_vocab_blk_val) cudaFree(d_vocab_blk_val);
    if (d_vocab_blk_val2) cudaFree(d_vocab_blk_val2);
    if (d_vocab_blk_id) cudaFree(d_vocab_blk_id);
    if (d_mtp_margin) cudaFree(d_mtp_margin);
    if (h_mtp_margin_pin) cudaFreeHost(h_mtp_margin_pin);
    if (mtp.d_fold) cudaFree(mtp.d_fold);
    if (mtp.d_fold_fp8) cudaFree(mtp.d_fold_fp8);
    if (mtp.d_fold_s) cudaFree(mtp.d_fold_s);
    if (mtp.d_fbias) cudaFree(mtp.d_fbias);
    if (mtp.d_hidden_out_w) cudaFree(mtp.d_hidden_out_w);
    if (mtp.d_hidden_out_b) cudaFree(mtp.d_hidden_out_b);
    if (mtp.d_hot_vocab_ids) cudaFree(mtp.d_hot_vocab_ids);
    if (mtp.d_full_to_hot) cudaFree(mtp.d_full_to_hot);
    if (d_mtp_draft_q) cudaFree(d_mtp_draft_q);
    if (d_mtp_draft_q_tok) cudaFree(d_mtp_draft_q_tok);
    if (d_mtp_draft_params) cudaFree(d_mtp_draft_params);
    if (h_mtp_draft_params_pin) cudaFreeHost(h_mtp_draft_params_pin);
    mtp.unembed_hot.free_dev();
    if (ev_prof_init) {
        if (ev_step_e0) cudaEventDestroy(ev_step_e0);
        if (ev_step_e1) cudaEventDestroy(ev_step_e1);
        if (ev_step_u0) cudaEventDestroy(ev_step_u0);
        if (ev_step_u1) cudaEventDestroy(ev_step_u1);
        if (ev_mtp_a0) cudaEventDestroy(ev_mtp_a0);
        if (ev_mtp_a1) cudaEventDestroy(ev_mtp_a1);
        if (ev_mtp_d0) cudaEventDestroy(ev_mtp_d0);
        if (ev_mtp_d1) cudaEventDestroy(ev_mtp_d1);
        for (int l = 0; l < kNumLayers; ++l) {
            for (int k = 0; k < 10; ++k) {
                if (ev_l[l][k]) cudaEventDestroy(ev_l[l][k]);
            }
        }
        ev_prof_init = false;
    }
    if (cublas) cublasDestroy(cublas);
    for (auto& kv : lt_mxfp8_cache) {
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
        if (kv.second.lD) cublasLtMatrixLayoutDestroy(kv.second.lD);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    lt_mxfp8_cache.clear();
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    if (d_cublas_ws) cudaFree(d_cublas_ws);
    if (d_one_f32) cudaFree(d_one_f32);
    if (pick_ready_ev) cudaEventDestroy(pick_ready_ev);
    if (pick_d2h_ev) cudaEventDestroy(pick_d2h_ev);
    if (l2_fork_ev) cudaEventDestroy(l2_fork_ev);
    if (l2_join_ev) cudaEventDestroy(l2_join_ev);
    if (final_done_ev) cudaEventDestroy(final_done_ev);
    if (embed_h2d_ev) cudaEventDestroy(embed_h2d_ev);
    if (la_start_ev) cudaEventDestroy(la_start_ev);
    if (la_ready_ev) cudaEventDestroy(la_ready_ev);
    if (la_d2h_ev) cudaEventDestroy(la_d2h_ev);
    if (stage_gu_ready_ev) cudaEventDestroy(stage_gu_ready_ev);
    if (stage_ready_ev) cudaEventDestroy(stage_ready_ev);
    if (down_done_ev) cudaEventDestroy(down_done_ev);
    if (down_done_ev_alt) cudaEventDestroy(down_done_ev_alt);
    for (int s = 0; s < 2; ++s) {
        if (promo_done_ev[s]) cudaEventDestroy(promo_done_ev[s]);
    }
    if (d2h_evict_ev) cudaEventDestroy(d2h_evict_ev);
    for (int w = 0; w < kMaxPrefillWaves; ++w) {
        if (wave_ready_ev[w]) cudaEventDestroy(wave_ready_ev[w]);
        if (wave_aux_ev[w]) cudaEventDestroy(wave_aux_ev[w]);
    }
    for (int s = 0; s < 2; ++s) {
        if (wave_done_ev[s]) cudaEventDestroy(wave_done_ev[s]);
    }
    if (compute_stream) cudaStreamDestroy(compute_stream);
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (copy_stream2) cudaStreamDestroy(copy_stream2);
    if (d2h_stream) cudaStreamDestroy(d2h_stream);
    if (pick_stream) cudaStreamDestroy(pick_stream);
    if (l2_prefetch_stream) cudaStreamDestroy(l2_prefetch_stream);
    if (d_l2_front_ranges) cudaFree(d_l2_front_ranges);
    if (d_l2_post_ranges) cudaFree(d_l2_post_ranges);
    if (h_embed && !h_embed_is_mmap) cudaFreeHost(h_embed);
    h_embed = nullptr;
    h_embed_is_mmap = false;
    embed_shard.close_map();
    if (h_emb_pin) cudaFreeHost(h_emb_pin);
    if (h_rpos_pin) cudaFreeHost(h_rpos_pin);
    if (h_rseg_pin) cudaFreeHost(h_rseg_pin);
    if (h_rslot_pin) cudaFreeHost(h_rslot_pin);
    if (h_seg_pin) cudaFreeHost(h_seg_pin);
    if (h_global_segs_pin) cudaFreeHost(h_global_segs_pin);
    if (h_conv_segs_pin) cudaFreeHost(h_conv_segs_pin);
    if (h_tiles_pin) cudaFreeHost(h_tiles_pin);
    if (h_greedy_pin) cudaFreeHost(h_greedy_pin);
    if (h_sample_params_pin) cudaFreeHost(h_sample_params_pin);
    if (h_sample_logprob_pin) cudaFreeHost(h_sample_logprob_pin);
    if (h_mtp_verify_drafts_pin) cudaFreeHost(h_mtp_verify_drafts_pin);
    if (h_mtp_verify_out_pin) cudaFreeHost(h_mtp_verify_out_pin);
    if (h_batch_verify_out_pin) cudaFreeHost(h_batch_verify_out_pin);
    if (h_conv_rewind_reqs_pin) cudaFreeHost(h_conv_rewind_reqs_pin);
    if (h_mtp_walk_pin) cudaFreeHost(h_mtp_walk_pin);
    if (h_la_pick_pin) cudaFreeHost(h_la_pick_pin);
    if (d_rpos) cudaFree(d_rpos);
    if (d_rseg) cudaFree(d_rseg);
    if (d_rslot) cudaFree(d_rslot);
    if (d_segs) cudaFree(d_segs);
    if (d_global_segs) cudaFree(d_global_segs);
    if (d_conv_segs) cudaFree(d_conv_segs);
    if (d_tiles) cudaFree(d_tiles);
    if (d_sample_params) cudaFree(d_sample_params);
    if (d_sample_logprob) cudaFree(d_sample_logprob);
    if (d_sample_scratch) cudaFree(d_sample_scratch);
    if (d_mtp_verify_drafts) cudaFree(d_mtp_verify_drafts);
    if (d_mtp_verify_out) cudaFree(d_mtp_verify_out);
    if (d_batch_verify_out) cudaFree(d_batch_verify_out);
    if (d_conv_rewind_reqs) cudaFree(d_conv_rewind_reqs);
    if (d_qkpv_counts) cudaFree(d_qkpv_counts);
    if (d_mtp_qkpv_counts) cudaFree(d_mtp_qkpv_counts);
    if (d_la_normed) cudaFree(d_la_normed);
    if (d_la_scores) cudaFree(d_la_scores);
    if (d_la_pick) cudaFree(d_la_pick);
    if (d_la_wts) cudaFree(d_la_wts);
    unembed.free_dev();
    for (int l = 0; l < kNumLayers; ++l) {
        dense[l].w_fused.free_dev();
        dense[l].wk.free_dev();
        dense[l].wv.free_dev();
        dense[l].wo.free_dev();
        if (d_kc[l]) cudaFree(d_kc[l]);
        if (d_vc[l]) cudaFree(d_vc[l]);
    }
    for (int g = 0; g < 8; ++g) {
        if (d_kc_fp8[g]) cudaFree(d_kc_fp8[g]);
        if (d_kc_sf[g]) cudaFree(d_kc_sf[g]);
        if (d_vc_fp8[g]) cudaFree(d_vc_fp8[g]);
        if (d_vc_sf[g]) cudaFree(d_vc_sf[g]);
        if (d_dsa_wk[g]) cudaFree(d_dsa_wk[g]);
        if (d_dsa_wq[g]) cudaFree(d_dsa_wq[g]);
        if (d_dsa_alpha[g]) cudaFree(d_dsa_alpha[g]);
        if (d_dsa_qb[g]) cudaFree(d_dsa_qb[g]);
        if (d_dsa_idx_k[g]) cudaFree(d_dsa_idx_k[g]);
        if (d_dsa_idx_ks[g]) cudaFree(d_dsa_idx_ks[g]);
        if (d_dsa_ksum[g]) cudaFree(d_dsa_ksum[g]);
        if (d_dsa_vsum[g]) cudaFree(d_dsa_vsum[g]);
    }
    if (d_conv_state_buf) cudaFree(d_conv_state_buf);
    if (d_conv_bak_buf) cudaFree(d_conv_bak_buf);
    if (d_conv_hist_buf) cudaFree(d_conv_hist_buf);
    if (d_rewind_sites) cudaFree(d_rewind_sites);
    if (d_taps) cudaFree(d_taps);
    if (d_taps_g2_f32) cudaFree(d_taps_g2_f32);
    if (d_iota_ids) cudaFree(d_iota_ids);
    if (d_p) cudaFree(d_p);
    if (d_blocks) cudaFree(d_blocks);
    if (d_block_rrs) cudaFree(d_block_rrs);
    if (d_partial) cudaFree(d_partial);
    if (d_pick) cudaFree(d_pick);
    if (d_wts) cudaFree(d_wts);
    if (d_logits) cudaFree(d_logits);
    if (d_top1_val) cudaFree(d_top1_val);
    if (d_top1_id) cudaFree(d_top1_id);
    if (d_mtp_newest_f) cudaFree(d_mtp_newest_f);
    if (d_mtp_walk) cudaFree(d_mtp_walk);
    if (d_shared_arena) cudaFree(d_shared_arena);
    if (d_mlp_normed_sep) cudaFree(d_mlp_normed_sep);
    if (d_steer_vecs) cudaFree(d_steer_vecs);
    if (d_steer_scales) cudaFree(d_steer_scales);
    if (d_steer_mode) cudaFree(d_steer_mode);
    lm_slab.free_all();
    lora.free_dev();
    loop_b5.free_dev();
    for (int l = 0; l < MTP_LAYERS; ++l) {
        mtp.layers[l].qkv_proj.free_dev();
        mtp.layers[l].ctx_kv_proj.free_dev();
        mtp.layers[l].o_proj.free_dev();
        mtp.layers[l].gu_proj.free_dev();
        mtp.layers[l].down_proj.free_dev();
        if (d_mtp_kc[l]) cudaFree(d_mtp_kc[l]);
        if (d_mtp_vc[l]) cudaFree(d_mtp_vc[l]);
    }
}

void InklingEngine::make_linear(const uint16_t* h_bf16, int N, int K, DenseFormat fmt, LinearWeight& out) {
    out.N = N;
    out.K = K;
    out.fmt = fmt;
    const size_t bf16_bytes = static_cast<size_t>(N) * K * sizeof(uint16_t);
    if (fmt == DenseFormat::BF16) {
        INKD_CUDA_CHECK(cudaMalloc(&out.d_bf16, bf16_bytes));
        INKD_CUDA_CHECK(cudaMemcpy(out.d_bf16, h_bf16, bf16_bytes, cudaMemcpyHostToDevice));
        return;
    }
    // Tile large matrices (e.g. unembed N=201024 = 1.73 GiB -> 72 MiB tile!) to avoid huge init VRAM spikes!
    const bool can_tile = (fmt != DenseFormat::MXFP8) && (N > 16384);
    const int tile_n = can_tile ? 8192 : N;
    uint16_t* tmp = nullptr;
    INKD_CUDA_CHECK(cudaMalloc(&tmp, static_cast<size_t>(tile_n) * K * sizeof(uint16_t)));
    if (fmt == DenseFormat::NF12) {
        int ng = K / 32;
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nf12_q, static_cast<size_t>(N) * ng * 12 * sizeof(uint32_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nf12_s, static_cast<size_t>(N) * ng * sizeof(half)));
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int cn = std::min(tile_n, N - n0);
            INKD_CUDA_CHECK(cudaMemcpy(tmp, h_bf16 + static_cast<size_t>(n0) * K,
                                       static_cast<size_t>(cn) * K * sizeof(uint16_t), cudaMemcpyHostToDevice));
            dim3 grid(cn, (ng + 127) / 128, 1);
            ink_quantize_nf12<<<grid, 128>>>(
                tmp, out.d_nf12_q + static_cast<size_t>(n0) * ng * 12,
                out.d_nf12_s + static_cast<size_t>(n0) * ng, cn, K);
            INKD_CUDA_CHECK(cudaGetLastError());
        }
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else if (fmt == DenseFormat::NVFP4) {
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_q, static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_s, static_cast<size_t>(N) * (K / 16) * sizeof(uint8_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_g, static_cast<size_t>(N) * sizeof(float)));
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int cn = std::min(tile_n, N - n0);
            INKD_CUDA_CHECK(cudaMemcpy(tmp, h_bf16 + static_cast<size_t>(n0) * K,
                                       static_cast<size_t>(cn) * K * sizeof(uint16_t), cudaMemcpyHostToDevice));
            ink_quantize_nvfp4<<<cn, 256>>>(
                tmp, out.d_nvfp4_q + static_cast<size_t>(n0) * (K / 8),
                out.d_nvfp4_s + static_cast<size_t>(n0) * (K / 16),
                out.d_nvfp4_g + n0, cn, K);
            INKD_CUDA_CHECK(cudaGetLastError());
        }
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else if (fmt == DenseFormat::MXFP8) {
        INKD_CUDA_CHECK(cudaMemcpy(tmp, h_bf16, bf16_bytes, cudaMemcpyHostToDevice));
        out.mxfp8_s_bytes = ink_mxfp8_scale_bytes(N, K);
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8, static_cast<size_t>(N) * K * sizeof(__nv_fp8_e4m3)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_mxfp8_s, out.mxfp8_s_bytes));
        const int Npad = (N + 127) & ~127;
        dim3 grid(((K >> 3) + 255) / 256, Npad, 1);
        ink_quantize_mxfp8_2d_v2<<<grid, 256>>>(tmp, out.d_fp8, out.d_mxfp8_s, N, K);
        INKD_CUDA_CHECK(cudaGetLastError());
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8, static_cast<size_t>(N) * K * sizeof(__nv_fp8_e4m3)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8_s, static_cast<size_t>(N) * sizeof(float)));
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int cn = std::min(tile_n, N - n0);
            INKD_CUDA_CHECK(cudaMemcpy(tmp, h_bf16 + static_cast<size_t>(n0) * K,
                                       static_cast<size_t>(cn) * K * sizeof(uint16_t), cudaMemcpyHostToDevice));
            ink_quantize_fp8_rowwise<<<cn, 256>>>(
                tmp, out.d_fp8 + static_cast<size_t>(n0) * K, out.d_fp8_s + n0, cn, K);
            INKD_CUDA_CHECK(cudaGetLastError());
        }
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    }
    cudaFree(tmp);
}

void InklingEngine::fp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, int M, uint16_t* d_y, cudaStream_t st) {
    // Native Blackwell sm_120a FP8 E4M3 x E4M3 -> BF16 Tensor Core GEMM (624+ TFLOPS!) with cached heuristic!
    cublasLtMatmulDesc_t desc;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32, sizeof(d_one_f32)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one_f32, sizeof(d_one_f32)));

    cublasLtMatrixLayout_t lA, lB, lC, lD;
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, w.K, w.N, w.K));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, w.K, M, w.K));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, w.N, M, w.N));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_16BF, w.N, M, w.N));

    const size_t ws_sz = 32ull << 20;
    const uint64_t key = (static_cast<uint64_t>(w.N) << 36) ^ (static_cast<uint64_t>(M) << 18) ^ static_cast<uint64_t>(w.K);
    auto it = lt_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo;
    if (it == lt_algo_cache.end()) {
        cublasLtMatmulPreference_t pref;
        INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
        cublasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        INKD_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(cublas_lt, desc, lA, lB, lC, lD, pref, 1, &heur, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) throw std::runtime_error("No cublasLt FP8 heuristic found");
        algo = heur.algo;
        lt_algo_cache.emplace(key, algo);
    } else {
        algo = it->second;
    }

    float alpha = 1.0f, beta = 0.0f;
    INKD_CUBLAS_CHECK(cublasLtMatmul(
        cublas_lt, desc, &alpha,
        w.d_fp8, lA, x_fp8, lB, &beta,
        nullptr, lC, d_y, lD,
        &algo, d_lt_ws, ws_sz, st));

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatrixLayoutDestroy(lD);
    cublasLtMatmulDescDestroy(desc);
}

void InklingEngine::mxfp8_gemm_lt_raw(const LinearWeight& w, const __nv_fp8_e4m3* x_fp8, const uint8_t* x_sf, int M, uint16_t* d_y, cudaStream_t st) {
    // Native Blackwell sm_120a MXFP8 (VEC32_UE8M0) Tensor Core GEMM (universal M >= 16 + cached descriptors/layouts/algo!)
    const size_t ws_sz = 32ull << 20;
    const uint64_t key = (static_cast<uint64_t>(w.N) << 36) ^ (static_cast<uint64_t>(M) << 18) ^ static_cast<uint64_t>(w.K);
    auto it = lt_mxfp8_cache.find(key);
    if (it == lt_mxfp8_cache.end()) {
        if (lt_mxfp8_cache.size() >= 256) {
            for (auto& kv : lt_mxfp8_cache) {
                cublasLtMatrixLayoutDestroy(kv.second.lA);
                cublasLtMatrixLayoutDestroy(kv.second.lB);
                cublasLtMatrixLayoutDestroy(kv.second.lC);
                cublasLtMatrixLayoutDestroy(kv.second.lD);
                cublasLtMatmulDescDestroy(kv.second.desc);
            }
            lt_mxfp8_cache.clear();
        }
        LtMxfp8Plan plan{};
        INKD_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.d_mxfp8_s, sizeof(w.d_mxfp8_s)));
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));
        INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, w.K, w.N, w.K));
        INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, w.K, M, w.K));
        INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, w.N, M, w.N));
        INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lD, CUDA_R_16BF, w.N, M, w.N));
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cap_st);
        const bool can_autotune = (cap_st == cudaStreamCaptureStatusNone) && (M <= 512);
        struct Cand { cublasLtMatmulAlgo_t algo; size_t ws; };
        Cand cands[16];
        int n_cands = 0;
        auto gather = [&](size_t cap_ws, int max_k) {
            cublasLtMatmulPreference_t pref;
            INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap_ws, sizeof(cap_ws)));
            cublasLtMatmulHeuristicResult_t heurs[8];
            int ret = 0;
            INKD_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(cublas_lt, plan.desc, plan.lA, plan.lB, plan.lC, plan.lD, pref, max_k, heurs, &ret));
            cublasLtMatmulPreferenceDestroy(pref);
            for (int h = 0; h < ret && n_cands < 16; ++h) {
                if (heurs[h].state == CUBLAS_STATUS_SUCCESS) {
                    cands[n_cands++] = {heurs[h].algo, cap_ws};
                }
            }
        };
        gather(ws_sz, can_autotune ? 6 : 1);
        if (can_autotune) gather(0, 6);
        if (n_cands == 0) {
            cublasLtMatrixLayoutDestroy(plan.lA); cublasLtMatrixLayoutDestroy(plan.lB);
            cublasLtMatrixLayoutDestroy(plan.lC); cublasLtMatrixLayoutDestroy(plan.lD);
            cublasLtMatmulDescDestroy(plan.desc);
            throw std::runtime_error("No cublasLt MXFP8 heuristic found");
        }
        plan.algo = cands[0].algo;
        plan.ws_bytes = cands[0].ws;
        if (can_autotune && n_cands > 1) {
            cudaEvent_t te0 = nullptr, te1 = nullptr;
            INKD_CUDA_CHECK(cudaEventCreate(&te0));
            INKD_CUDA_CHECK(cudaEventCreate(&te1));
            float alpha_t = 1.0f, beta_t = 0.0f;
            float best_ms = 1e30f;
            for (int c = 0; c < n_cands; ++c) {
                void* cws = (cands[c].ws > 0) ? d_lt_ws : nullptr;
                cublasStatus_t st_w = cublasLtMatmul(
                    cublas_lt, plan.desc, &alpha_t,
                    w.d_fp8, plan.lA, x_fp8, plan.lB, &beta_t,
                    nullptr, plan.lC, d_y, plan.lD,
                    &cands[c].algo, cws, cands[c].ws, st);
                if (st_w != CUBLAS_STATUS_SUCCESS) continue;
                INKD_CUDA_CHECK(cudaEventRecord(te0, st));
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(
                        cublas_lt, plan.desc, &alpha_t,
                        w.d_fp8, plan.lA, x_fp8, plan.lB, &beta_t,
                        nullptr, plan.lC, d_y, plan.lD,
                        &cands[c].algo, cws, cands[c].ws, st);
                }
                INKD_CUDA_CHECK(cudaEventRecord(te1, st));
                INKD_CUDA_CHECK(cudaEventSynchronize(te1));
                float ms = 0.0f;
                INKD_CUDA_CHECK(cudaEventElapsedTime(&ms, te0, te1));
                if (ms < best_ms) {
                    best_ms = ms;
                    plan.algo = cands[c].algo;
                    plan.ws_bytes = cands[c].ws;
                }
            }
            cudaEventDestroy(te0);
            cudaEventDestroy(te1);
        }
        it = lt_mxfp8_cache.emplace(key, plan).first;
    } else {
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.d_mxfp8_s, sizeof(w.d_mxfp8_s)));
        INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));
    }
    const auto& plan = it->second;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st_run = cublasLtMatmul(
        cublas_lt, plan.desc, &alpha,
        w.d_fp8, plan.lA, x_fp8, plan.lB, &beta,
        nullptr, plan.lC, d_y, plan.lD,
        &plan.algo, d_lt_ws, ws_sz, st);
    if (st_run != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[mxfp8-err] st=%d N=%d K=%d M=%d ws=%zu d_lt_ws=%p d_fp8=%p x_fp8=%p d_y=%p w_s=%p x_sf=%p\n",
                (int)st_run, w.N, w.K, M, plan.ws_bytes, d_lt_ws, w.d_fp8, x_fp8, d_y, w.d_mxfp8_s, x_sf);
        INKD_CUBLAS_CHECK(st_run);
    }
}

void InklingEngine::linear_forward(const LinearWeight& w, const uint16_t* d_x, int M, void* d_y, bool out_f32, cudaStream_t st) {
    if (w.fmt == DenseFormat::BF16) {
        // Row-major: Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major: Y^T[N, M] = W^T[N, K]^T(=W col-major [K, N])^T @ X^T[K, M]
        float alpha = 1.0f, beta = 0.0f;
        INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
        cudaDataType out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        INKD_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.N, M, w.K,
            &alpha,
            w.d_bf16, CUDA_R_16BF, w.K,
            d_x, CUDA_R_16BF, w.K,
            &beta,
            d_y, out_type, w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }
    if (w.fmt == DenseFormat::NF12) {
        const bool use_pdl = ink_env_pdl_enabled();
        if (M == 1) {
            int blocks = (w.N + 7) / 8;
            ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                ink_nf12_gemv_2r<1>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M <= 8) {
            int blocks = (w.N + 7) / 8;
            if (M <= 4)
                ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                    ink_nf12_gemv_2r<4>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 5)
                ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                    ink_nf12_gemv_2r<5>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                    ink_nf12_gemv_2r<6>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                    ink_nf12_gemv_2r<7>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_launch_pdl(use_pdl, dim3(blocks), dim3(128), 0, st,
                    ink_nf12_gemv_2r<8>, d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else {
            // Prefill (M > 8): dequant NF12 -> BF16 scratch on the fly (1.5 TB/s!) then cuBLAS BF16 Tensor Core GEMM!
            if (static_cast<size_t>(w.N) * w.K > static_cast<size_t>(15104) * H) {
                throw std::runtime_error("NF12 prefill dequant_tmp overflow (N*K > 15104*H)");
            }
            int total_blks = w.K >> 3;
            dim3 grid(w.N, (total_blks + 127) / 128, 1);
            ink_dequant_nf12_to_bf16<<<grid, 128, 0, st>>>(w.d_nf12_q, w.d_nf12_s, d_dequant_tmp, w.N, w.K);
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            cudaDataType out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.N, M, w.K, &alpha,
                d_dequant_tmp, CUDA_R_16BF, w.K,
                d_x, CUDA_R_16BF, w.K, &beta,
                d_y, out_type, w.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    if (w.fmt == DenseFormat::NVFP4) {
        const bool tc_ok = (M >= 2 && M <= 8) && ((w.K & 127) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w.d_nvfp4_q) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w.d_nvfp4_s) & 7u) == 0u);
        if (M == 1) {
            int blocks = (w.N + 3) / 4;
            ink_nvfp4_gemv<1><<<blocks, 128, 0, st>>>(d_x, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (tc_ok) {
            int blocks = (w.N + 15) / 16;
            ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(256), 0, st,
                ink_nvfp4_tc_m8_k128_pf<8, 3>,
                d_x, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M <= 4) {
            int blocks = (w.N + 7) / 8;
            ink_nvfp4_gemv_hw2r<4><<<blocks, 128, 0, st>>>(d_x, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M <= 8) {
            int blocks = (w.N + 7) / 8;
            ink_nvfp4_gemv_hw2r<8><<<blocks, 128, 0, st>>>(d_x, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (static_cast<size_t>(w.N) * w.K <= static_cast<size_t>(15104) * H && d_dequant_tmp != nullptr) {
            // Prefill (M > 8, e.g. mtp_absorb): dequant NVFP4 -> BF16 scratch + cuBLAS Tensor Core GEMM!
            int nb = w.K >> 4;
            dim3 grid(w.N, (nb + 127) / 128, 1);
            ink_dequant_nvfp4_to_bf16<<<grid, 128, 0, st>>>(w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_dequant_tmp, w.N, w.K);
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            cudaDataType out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.N, M, w.K, &alpha,
                d_dequant_tmp, CUDA_R_16BF, w.K,
                d_x, CUDA_R_16BF, w.K, &beta,
                d_y, out_type, w.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            int blocks = (w.N + 7) / 8;
            for (int m0 = 0; m0 < M; m0 += 8) {
                int bm = std::min(8, M - m0);
                void* yp = out_f32 ? static_cast<void*>(static_cast<float*>(d_y) + static_cast<size_t>(m0) * w.N)
                                   : static_cast<void*>(static_cast<uint16_t*>(d_y) + static_cast<size_t>(m0) * w.N);
                ink_nvfp4_gemv_hw2r<8><<<blocks, 128, 0, st>>>(d_x + static_cast<size_t>(m0) * w.K, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, yp, bm, w.N, w.K, out_f32 ? 1 : 0);
            }
        }
        return;
    }
    if (w.fmt == DenseFormat::MXFP8) {
        if (M == 1) {
            if ((w.K & 31) == 0 && w.N >= 2048) {
                int blocks = (w.N + 7) / 8;
                ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(128), 0, st,
                    ink_mxfp8_gemv_2r_nc_pf<1, false, false>,
                    d_x, (const __nv_fp8_e4m3*)w.d_fp8, (const uint8_t*)w.d_mxfp8_s, d_y,
                    (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr,
                    1, w.N, w.K, out_f32 ? 1 : 0);
            } else {
                int blocks = (w.N + 3) / 4;
                ink_mxfp8_gemv_1r<1><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            }
        } else if (M >= 2 && M <= 8 && w.N >= 1024 && (w.K & 63) == 0) {
            // Coalesced uint4 + 1-xpose4x4 + 1-step SW prefetch MXFP8 Tensor Core (1,423..1,607 GB/s COLD-L2!) + PDL!
            int blocks = (w.N + 15) / 16;
            ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(256), 0, st,
                ink_mxfp8_tc_m8_k64_u4_pf<false, false, 16, 8, 2>,
                d_x, (const __nv_fp8_e4m3*)w.d_fp8, (const uint8_t*)w.d_mxfp8_s, d_y,
                (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr, (uint16_t*)nullptr,
                M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M <= 8) {
            int blocks = (w.N + 7) / 8;
            if (M <= 4)
                ink_mxfp8_gemv_2r<4><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_mxfp8_gemv_2r<6><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_mxfp8_gemv_2r<7><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_mxfp8_gemv_2r<8><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M >= 9 && M <= 15) {
            // Eliminate M=9..15 MXFP8 dequant-to-BF16 cliff (2.1x faster, BF16 activations, 0 extra VRAM!)
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int bm = std::min(8, M - m0);
                const uint16_t* xp = d_x + static_cast<size_t>(m0) * w.K;
                void* yp = out_f32 ? static_cast<void*>(static_cast<float*>(d_y) + static_cast<size_t>(m0) * w.N)
                                   : static_cast<void*>(static_cast<uint16_t*>(d_y) + static_cast<size_t>(m0) * w.N);
                if (bm >= 2 && w.N >= 2048 && (w.K & 63) == 0) {
                    int blocks = (w.N + 15) / 16;
                    ink_mxfp8_tc_m8_k64_u4_pf<false, false, 16, 8, 2><<<blocks, 256, 0, st>>>(
                        xp, w.d_fp8, w.d_mxfp8_s, yp, nullptr, nullptr, nullptr, nullptr, nullptr, bm, w.N, w.K, out_f32 ? 1 : 0);
                } else if (bm == 1 && (w.K & 31) == 0 && w.N >= 2048) {
                    int blocks = (w.N + 7) / 8;
                    ink_mxfp8_gemv_2r_nc_pf<1, false, false><<<blocks, 128, 0, st>>>(
                        xp, w.d_fp8, w.d_mxfp8_s, yp, nullptr, nullptr, nullptr, nullptr, nullptr, 1, w.N, w.K, out_f32 ? 1 : 0);
                } else {
                    int blocks = (w.N + 7) / 8;
                    if (bm <= 4)
                        ink_mxfp8_gemv_2r<4><<<blocks, 128, 0, st>>>(xp, w.d_fp8, w.d_mxfp8_s, yp, bm, w.N, w.K, out_f32 ? 1 : 0);
                    else
                        ink_mxfp8_gemv_2r<8><<<blocks, 128, 0, st>>>(xp, w.d_fp8, w.d_mxfp8_s, yp, bm, w.N, w.K, out_f32 ? 1 : 0);
                }
            }
        } else if (!out_f32 && M >= 16 && (w.N % 16) == 0 && (w.K % 32) == 0) {
            const int Mpad = (M + 127) & ~127;
            dim3 qg(((w.K >> 3) + 255) / 256, Mpad, 1);
            ink_quantize_mxfp8_2d_v2<<<qg, 256, 0, st>>>(d_x, d_x_fp8, d_x_mxfp8_s, M, w.K);
            mxfp8_gemm_lt_raw(w, d_x_fp8, d_x_mxfp8_s, M, static_cast<uint16_t*>(d_y), st);
        } else {
            if (static_cast<size_t>(w.N) * w.K > static_cast<size_t>(15104) * H) {
                throw std::runtime_error("MXFP8 prefill dequant_tmp overflow");
            }
            int total_blks = w.K >> 3;
            dim3 grid(w.N, (total_blks + 127) / 128, 1);
            ink_dequant_mxfp8_to_bf16<<<grid, 128, 0, st>>>(w.d_fp8, w.d_mxfp8_s, d_dequant_tmp, w.N, w.K);
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            cudaDataType out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.N, M, w.K, &alpha,
                d_dequant_tmp, CUDA_R_16BF, w.K,
                d_x, CUDA_R_16BF, w.K, &beta,
                d_y, out_type, w.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    // FP8 row-wise (M == 1: 1-row/warp; M == 2..8 & N >= 2048: 2-row/warp 1.15x faster cold-L2;
    //               M >= 64 & M%16==0 & BF16 out: native Blackwell 624 TFLOPS cublasLt FP8!)
    if (M <= 8) {
        if (M >= 2 && w.N >= 2048 && (w.K & 63) == 0) {
            int blocks = (w.N + 15) / 16;
            ink_fp8_tc_m8_k64_u4_pf<false, false, 8, 2><<<blocks, 256, 0, st>>>(
                d_x, w.d_fp8, w.d_fp8_s, d_y, nullptr, nullptr, nullptr, nullptr, nullptr, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (M >= 2 && w.N >= 2048) {
            int blocks = (w.N + 7) / 8;
            if (M <= 4)
                ink_fp8_gemv_2r<4><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_fp8_gemv_2r<6><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_fp8_gemv_2r<7><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_fp8_gemv_2r<8><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else if (w.N <= 4608) {
            int blocks = (w.N + 1) / 2;
            if (M == 1)
                ink_fp8_gemv_2w<1><<<blocks, 64, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M <= 4)
                ink_fp8_gemv_2w<4><<<blocks, 64, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_fp8_gemv_2w<6><<<blocks, 64, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_fp8_gemv_2w<7><<<blocks, 64, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_fp8_gemv_2w<8><<<blocks, 64, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        } else {
            int blocks = (w.N + 3) / 4;
            if (M == 1)
                ink_fp8_gemv<1><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M <= 4)
                ink_fp8_gemv<4><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_fp8_gemv<6><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_fp8_gemv<7><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_fp8_gemv<8><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_fp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
        }
    } else if (!out_f32 && M >= 64 && (M % 16) == 0 && (w.N % 16) == 0 && (w.K % 16) == 0) {
        if ((w.K % 8) == 0 && (w.K / 8) <= 1024) {
            ink_quantize_act_fp8_1pass<<<M, w.K / 8, 0, st>>>(d_x, d_x_fp8, d_x_fp8_s, M, w.K);
        } else {
            ink_quantize_act_fp8_rowwise<<<M, 256, 0, st>>>(d_x, d_x_fp8, d_x_fp8_s, M, w.K);
        }
        fp8_gemm_lt_raw(w, d_x_fp8, M, static_cast<uint16_t*>(d_y), st);
        dim3 gsc(((w.N / 4) + 255) / 256, M, 1);
        ink_scale_bf16_rc<<<gsc, 256, 0, st>>>(static_cast<uint16_t*>(d_y), d_x_fp8_s, w.d_fp8_s, M, w.N);
    } else {
        if (static_cast<size_t>(w.N) * w.K > static_cast<size_t>(15104) * H) {
            throw std::runtime_error("FP8 prefill dequant_tmp overflow (N*K > 15104*H)");
        }
        int total_blks = w.K >> 3;
        dim3 grid(w.N, (total_blks + 127) / 128, 1);
        ink_dequant_fp8_to_bf16<<<grid, 128, 0, st>>>(w.d_fp8, w.d_fp8_s, d_dequant_tmp, w.N, w.K);
        float alpha = 1.0f, beta = 0.0f;
        INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
        cudaDataType out_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        INKD_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            w.N, M, w.K, &alpha,
            d_dequant_tmp, CUDA_R_16BF, w.K,
            d_x, CUDA_R_16BF, w.K, &beta,
            d_y, out_type, w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void InklingEngine::load_dense_weights() {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<MappedSafetensors> shards(24);
    std::unordered_map<std::string, std::pair<int, TensorInfo>> idx;
    for (int i = 0; i < 24; ++i) {
        char fname[256];
        snprintf(fname, sizeof(fname), "%s/model-dense-%05d-of-00024.safetensors", cfg.model_dir.c_str(), i + 1);
        shards[i].open_file(fname, i, /*do_mmap=*/true);
        for (const auto& kv : shards[i].tensors) {
            idx.emplace(kv.first, std::make_pair(i, kv.second));
        }
    }

    auto get_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = idx.find(name);
        if (it == idx.end()) throw std::runtime_error("Missing dense tensor: " + name);
        return shards[it->second.first].data_ptr(it->second.second);
    };
    auto upload_raw = [&](const std::string& name, void** dst) {
        auto it = idx.find(name);
        if (it == idx.end()) throw std::runtime_error("Missing dense tensor: " + name);
        size_t nb = it->second.second.nbytes();
        INKD_CUDA_CHECK(cudaMalloc(dst, nb));
        INKD_CUDA_CHECK(cudaMemcpy(*dst, shards[it->second.first].data_ptr(it->second.second), nb, cudaMemcpyHostToDevice));
    };

    // Record embed.weight shard path/info for read-only MAP_SHARED mmap (saves 1.73 GiB pinned host RAM!)
    std::string embed_shard_path;
    TensorInfo embed_tensor_info{};
    {
        auto it = idx.at("model.llm.embed.weight");
        embed_shard_path = shards[it.first].path;
        embed_tensor_info = it.second;
    }
    upload_raw("model.llm.embed_norm.weight", reinterpret_cast<void**>(&d_embed_norm));
    upload_raw("model.llm.norm.weight", reinterpret_cast<void**>(&d_final_norm));
    upload_raw("model.llm.attn_res.output_query", reinterpret_cast<void**>(&d_output_query));
    {
        const auto& oq = idx.at("model.llm.attn_res.output_query");
        adapter_base_backup.output_query.resize(oq.second.nbytes() / sizeof(float));
        std::memcpy(adapter_base_backup.output_query.data(), shards[oq.first].data_ptr(oq.second), oq.second.nbytes());
    }
    // Unembed uses BF16 (when dense_fmt=BF16) or NF12 (even when dense_fmt=FP8/NVFP4 -> sharp logits!)
    // Eliminate 1.72 GiB duplicate `d_unembed_bf16_init`: record shard path/offset so `load_mtp_weights()` folds
    // phi & fbias using a tiny 36 MiB (4096-row) streaming BF16 tile -> 0.000000 quality loss & 0 init VRAM spike!
    const auto& unembed_entry = idx.at("model.llm.unembed.weight");
    const uint16_t* h_unembed = reinterpret_cast<const uint16_t*>(shards[unembed_entry.first].data_ptr(unembed_entry.second));
    DenseFormat unembed_fmt = (cfg.dense_fmt == DenseFormat::BF16) ? DenseFormat::BF16 : DenseFormat::NF12;
    make_linear(h_unembed, VOCAB, H, unembed_fmt, unembed);
    if (cfg.enable_mtp) {
        unembed_shard_path = shards[unembed_entry.first].path;
        unembed_file_off = shards[unembed_entry.first].payload_offset + unembed_entry.second.data_begin;
    } else {
        unembed_shard_path.clear();
        unembed_file_off = 0;
    }

    size_t dense_vram = unembed.vram_bytes();
    for (int l = 0; l < kNumLayers; ++l) {
        auto& ly = dense[l];
        ly.is_global = is_global_layer(l);
        ly.is_boundary = (l % 6) == 0;
        ly.blocks_in = (l + 5) / 6;

        char kn[160];
        if (l > 0) {
            snprintf(kn, sizeof(kn), "model.llm.attn_res.attn_queries.%d", l - 1);
            upload_raw(kn, reinterpret_cast<void**>(&ly.d_attn_q));
            const auto& aq = idx.at(kn);
            adapter_base_backup.attn_q[l].resize(aq.second.nbytes() / sizeof(float));
            std::memcpy(adapter_base_backup.attn_q[l].data(), shards[aq.first].data_ptr(aq.second), aq.second.nbytes());
        }
        snprintf(kn, sizeof(kn), "model.llm.attn_res.mlp_queries.%d", l);
        upload_raw(kn, reinterpret_cast<void**>(&ly.d_mlp_q));
        {
            const auto& mq = idx.at(kn);
            adapter_base_backup.mlp_q[l].resize(mq.second.nbytes() / sizeof(float));
            std::memcpy(adapter_base_backup.mlp_q[l].data(), shards[mq.first].data_ptr(mq.second), mq.second.nbytes());
        }

        auto pfx = "model.llm.layers." + std::to_string(l) + ".";
        if (ly.is_global) {
            upload_raw(pfx + "q_input_norm.weight", reinterpret_cast<void**>(&ly.d_q_norm));
            upload_raw(pfx + "k_input_norm.weight", reinterpret_cast<void**>(&ly.d_k_norm));
            upload_raw(pfx + "v_input_norm.weight", reinterpret_cast<void**>(&ly.d_v_norm));
            upload_raw(pfx + "attn.k_sconv.static_w", reinterpret_cast<void**>(&ly.d_k_sconv_w));
            upload_raw(pfx + "attn.v_sconv.static_w", reinterpret_cast<void**>(&ly.d_v_sconv_w));
            upload_raw(pfx + "attn.k_sconv.weight_proj", reinterpret_cast<void**>(&ly.d_k_sconv_proj));
            upload_raw(pfx + "attn.v_sconv.weight_proj", reinterpret_cast<void**>(&ly.d_v_sconv_proj));
        } else {
            upload_raw(pfx + "attn_norm.weight", reinterpret_cast<void**>(&ly.d_attn_norm));
            upload_raw(pfx + "attn.k_sconv.weight", reinterpret_cast<void**>(&ly.d_k_sconv_w));
            upload_raw(pfx + "attn.v_sconv.weight", reinterpret_cast<void**>(&ly.d_v_sconv_w));
        }
        upload_raw(pfx + "mlp_norm.weight", reinterpret_cast<void**>(&ly.d_mlp_norm));
        upload_raw(pfx + "attn_sconv.weight", reinterpret_cast<void**>(&ly.d_attn_sconv_w));
        upload_raw(pfx + "mlp_sconv.weight", reinterpret_cast<void**>(&ly.d_mlp_sconv_w));

        upload_raw(pfx + "attn.attn_sink_proj.weight", reinterpret_cast<void**>(&ly.d_sink_w));
        upload_raw(pfx + "attn.q_l2_clip.scale", reinterpret_cast<void**>(&ly.d_q_scale));
        upload_raw(pfx + "attn.rel_l2_clip.scale", reinterpret_cast<void**>(&ly.d_rel_scale));
        upload_raw(pfx + "attn.rel_logits_proj.proj", reinterpret_cast<void**>(&ly.d_rel_proj));
        upload_raw(pfx + "mlp.gate.weight", reinterpret_cast<void**>(&ly.d_router_w));
        upload_raw(pfx + "mlp.gate.bias", reinterpret_cast<void**>(&ly.d_router_bias));
        {
            const auto& rw = idx.at(pfx + "mlp.gate.weight");
            adapter_base_backup.router_w[l].resize(rw.second.nbytes() / sizeof(uint16_t));
            std::memcpy(adapter_base_backup.router_w[l].data(), shards[rw.first].data_ptr(rw.second), rw.second.nbytes());
            const auto& rb = idx.at(pfx + "mlp.gate.bias");
            adapter_base_backup.router_bias[l].resize(rb.second.nbytes() / sizeof(float));
            std::memcpy(adapter_base_backup.router_bias[l].data(), shards[rb.first].data_ptr(rb.second), rb.second.nbytes());
        }

        // Fused 2D attention projections (BF16 or NF12!):
        //   Local (40L): pack wq(6144)+wk(1024)+wv(1024)+wr(768)+gate(6144) = 15104 x H into ONE GEMM/GEMV!
        //   Global (8L): pack wq(6144)+wr(768)+gate(6144) = 13056 x H, plus separate wk(1024), wv(1024)!
        auto concat_rows = [&](const std::vector<std::pair<std::string, int>>& parts) {
            int tot_n = 0;
            for (const auto& pr : parts) tot_n += pr.second;
            std::vector<uint16_t> buf(static_cast<size_t>(tot_n) * H);
            size_t off = 0;
            for (const auto& pr : parts) {
                size_t cnt = static_cast<size_t>(pr.second) * H;
                std::memcpy(buf.data() + off, get_ptr(pfx + pr.first), cnt * sizeof(uint16_t));
                off += cnt;
            }
            return buf;
        };
        if (!ly.is_global) {
            auto packed = concat_rows({
                {"attn.wq_du.weight", Q_DIM}, {"attn.wk_dv.weight", KV_DIM},
                {"attn.wv_dv.weight", KV_DIM}, {"attn.wr_du.weight", REL_DIM},
                {"attn.gate_attn.weight", Q_DIM}});
            make_linear(packed.data(), Q_DIM + 2 * KV_DIM + REL_DIM + Q_DIM, H, cfg.dense_fmt, ly.w_fused);
        } else {
            auto packed = concat_rows({
                {"attn.wq_du.weight", Q_DIM}, {"attn.wr_du.weight", REL_DIM},
                {"attn.gate_attn.weight", Q_DIM}});
            make_linear(packed.data(), Q_DIM + REL_DIM + Q_DIM, H, cfg.dense_fmt, ly.w_fused);
            make_linear(reinterpret_cast<const uint16_t*>(get_ptr(pfx + "attn.wk_dv.weight")), KV_DIM, H, cfg.dense_fmt, ly.wk);
            make_linear(reinterpret_cast<const uint16_t*>(get_ptr(pfx + "attn.wv_dv.weight")), KV_DIM, H, cfg.dense_fmt, ly.wv);
        }
        make_linear(reinterpret_cast<const uint16_t*>(get_ptr(pfx + "attn.wo_ud.weight")), H, Q_DIM, cfg.dense_fmt, ly.wo);

        dense_vram += ly.w_fused.vram_bytes() + ly.wk.vram_bytes() + ly.wv.vram_bytes() + ly.wo.vram_bytes();
    }
    adapter_base_backup.captured = true;
    // Drop ~12-15 GiB of dead OS page cache for all 24 dense shards & trim glibc arenas!
    for (auto& sh : shards) sh.close_and_drop();
    shards.clear();
    idx.clear();
    // Map embed.weight read-only directly from its safetensors shard (0 pinned host RAM, clean OS page cache!)
    if (!embed_shard_path.empty()) {
        embed_shard.open_file(embed_shard_path, 0, /*do_mmap=*/true);
        h_embed = const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(embed_shard.data_ptr(embed_tensor_info)));
        h_embed_is_mmap = true;
    }
#ifdef __linux__
    malloc_trim(0);
#endif
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkd-dense] Loaded 48L dense backbone (fmt=%d, %.2f GiB VRAM, embed mmap'd 0 pinned RAM, page cache dropped) in %.1fs\n",
            static_cast<int>(cfg.dense_fmt), dense_vram / double(1ull << 30), dt);
}

void InklingEngine::setup_l2_prefetch() {
    int dev = 0, l2_bytes = 0, sms = 0;
    INKD_CUDA_CHECK(cudaGetDevice(&dev));
    INKD_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
    INKD_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    l2_sm_count = std::max(1, sms);
    size_t cap = (cfg.l2_prefetch_mib > 0)
        ? (static_cast<size_t>(cfg.l2_prefetch_mib) << 20)
        : (static_cast<size_t>(l2_bytes) / 4 * 3);
    if (l2_bytes > 0 && cap > static_cast<size_t>(l2_bytes)) {
        cap = static_cast<size_t>(l2_bytes);
    }

    std::vector<L2PrefetchRange> front_all(static_cast<size_t>(kNumLayers) * kL2MaxSlots, L2PrefetchRange{nullptr, 0});
    std::vector<L2PrefetchRange> post_all(static_cast<size_t>(kNumLayers) * kL2MaxSlots, L2PrefetchRange{nullptr, 0});

    auto push_range = [&](L2PrefetchRange* dst, int& n, size_t& used, const void* ptr, size_t nb) {
        if (!ptr || nb < 16 || used >= cap || n >= kL2MaxSlots) return;
        size_t take = std::min(nb, cap - used) & ~size_t(15);
        if (take == 0) return;
        dst[n++] = L2PrefetchRange{ptr, static_cast<uint64_t>(take)};
        used += take;
    };
    auto push_linear = [&](L2PrefetchRange* dst, int& n, size_t& used, const LinearWeight& w) {
        if (w.N <= 0 || w.K <= 0) return;
        if (w.fmt == DenseFormat::MXFP8) {
            push_range(dst, n, used, w.d_mxfp8_s, w.mxfp8_s_bytes);
            push_range(dst, n, used, w.d_fp8, static_cast<size_t>(w.N) * w.K);
        } else if (w.fmt == DenseFormat::FP8) {
            push_range(dst, n, used, w.d_fp8_s, static_cast<size_t>(w.N) * sizeof(float));
            push_range(dst, n, used, w.d_fp8, static_cast<size_t>(w.N) * w.K);
        } else if (w.fmt == DenseFormat::NVFP4) {
            push_range(dst, n, used, w.d_nvfp4_g, static_cast<size_t>(w.N) * sizeof(float));
            push_range(dst, n, used, w.d_nvfp4_s, static_cast<size_t>(w.N) * (w.K / 16));
            push_range(dst, n, used, w.d_nvfp4_q, static_cast<size_t>(w.N) * (w.K / 2));
        } else if (w.fmt == DenseFormat::NF12) {
            push_range(dst, n, used, w.d_nf12_s, static_cast<size_t>(w.N) * (w.K / 32) * sizeof(half));
            push_range(dst, n, used, w.d_nf12_q, static_cast<size_t>(w.N) * (w.K / 32) * 12 * sizeof(uint32_t));
        } else if (w.fmt == DenseFormat::BF16) {
            push_range(dst, n, used, w.d_bf16, static_cast<size_t>(w.N) * w.K * sizeof(uint16_t));
        }
    };
    auto calc_ctas = [&](const L2PrefetchRange* src, int n) -> int {
        uint64_t chunks = 0;
        for (int i = 0; i < n; ++i) {
            const uint64_t usable = src[i].bytes & ~15ull;
            chunks += (usable + 8191ull) / 8192ull;
        }
        return std::max(1, std::min(l2_sm_count, static_cast<int>((chunks + 127ull) / 128ull)));
    };

    size_t max_front = 0, max_post = 0, total_ranges = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& ly = dense[l];
        L2PrefetchRange* fr = front_all.data() + static_cast<size_t>(l) * kL2MaxSlots;
        L2PrefetchRange* pr = post_all.data() + static_cast<size_t>(l) * kL2MaxSlots;
        int nf = 0, np = 0;
        size_t uf = 0, up = 0;
        push_linear(fr, nf, uf, ly.w_fused);
        if (ly.is_global) {
            push_linear(fr, nf, uf, ly.wk);
            push_linear(fr, nf, uf, ly.wv);
        }
        push_linear(pr, np, up, ly.wo);
        push_range(pr, np, up, ly.d_router_w, static_cast<size_t>(kNumExperts) * H * sizeof(uint16_t));
        l2_front_count[l] = nf;
        l2_post_count[l] = np;
        l2_front_ctas[l] = (nf > 0) ? calc_ctas(fr, nf) : 0;
        l2_post_ctas[l] = (np > 0) ? calc_ctas(pr, np) : 0;
        max_front = std::max(max_front, uf);
        max_post = std::max(max_post, up);
        total_ranges += static_cast<size_t>(nf + np);
    }

    const size_t rbytes = front_all.size() * sizeof(L2PrefetchRange);
    INKD_CUDA_CHECK(cudaMalloc(&d_l2_front_ranges, rbytes));
    INKD_CUDA_CHECK(cudaMalloc(&d_l2_post_ranges, rbytes));
    INKD_CUDA_CHECK(cudaMemcpy(d_l2_front_ranges, front_all.data(), rbytes, cudaMemcpyHostToDevice));
    INKD_CUDA_CHECK(cudaMemcpy(d_l2_post_ranges, post_all.data(), rbytes, cudaMemcpyHostToDevice));

    if (cfg.l2_prefetch > 0) {
        fprintf(stderr,
                "[inkd-l2] Async L2 prefetch enabled (mode=%d%s, cap=%.1f MiB of %.1f MiB L2): "
                "%zu ranges across 48L (front<=%.1f MiB, post<=%.1f MiB)\n",
                cfg.l2_prefetch, (cfg.l2_prefetch == 2 ? " evict_last" : " normal"),
                cap / double(1ull << 20), l2_bytes / double(1ull << 20),
                total_ranges, max_front / double(1ull << 20), max_post / double(1ull << 20));
    }
}

void InklingEngine::l2_prefetch_front_begin(int l, cudaStream_t st) {
    if (cfg.l2_prefetch <= 0 || l < 0 || l >= kNumLayers || l2_front_count[l] <= 0 || !d_l2_front_ranges) return;
    const int pol = (cfg.l2_prefetch == 2) ? 2 : 1;
    INKD_CUDA_CHECK(cudaEventRecord(l2_fork_ev, st));
    INKD_CUDA_CHECK(cudaStreamWaitEvent(l2_prefetch_stream, l2_fork_ev, 0));
    INKD_CUDA_CHECK(launch_ink_l2_prefetch(
        d_l2_front_ranges + static_cast<size_t>(l) * kL2MaxSlots,
        l2_front_count[l], pol, l2_front_ctas[l], l2_prefetch_stream));
    INKD_CUDA_CHECK(cudaEventRecord(l2_join_ev, l2_prefetch_stream));
}

void InklingEngine::l2_prefetch_post_begin(int l, cudaStream_t st) {
    if (cfg.l2_prefetch <= 0 || l < 0 || l >= kNumLayers || l2_post_count[l] <= 0 || !d_l2_post_ranges) return;
    const int pol = (cfg.l2_prefetch == 2) ? 2 : 1;
    INKD_CUDA_CHECK(cudaEventRecord(l2_fork_ev, st));
    INKD_CUDA_CHECK(cudaStreamWaitEvent(l2_prefetch_stream, l2_fork_ev, 0));
    INKD_CUDA_CHECK(launch_ink_l2_prefetch(
        d_l2_post_ranges + static_cast<size_t>(l) * kL2MaxSlots,
        l2_post_count[l], pol, l2_post_ctas[l], l2_prefetch_stream));
    INKD_CUDA_CHECK(cudaEventRecord(l2_join_ev, l2_prefetch_stream));
}

void InklingEngine::l2_prefetch_end(int l, bool is_front, cudaStream_t st) {
    if (cfg.l2_prefetch <= 0 || l < 0 || l >= kNumLayers) return;
    // Front prefetch runs outside CUDA Graph capture — never stall compute_stream waiting for a pure L2 hint!
    // Post prefetch forks l2_prefetch_stream INSIDE layer_graph_cache capture, so CUDA Graph capture requires
    // joining l2_join_ev back onto `st` before cudaStreamEndCapture (placed after `wo`, so it adds ~0 us wait).
    if (!is_front && l2_post_count[l] > 0) {
        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, l2_join_ev, 0));
    }
}

void InklingEngine::load_mtp_weights() {
    auto t0 = std::chrono::steady_clock::now();
    MappedSafetensors ms;
    const std::string mtp_path = cfg.mtp_weights_path.empty()
        ? (cfg.model_dir + "/mtp.safetensors")
        : cfg.mtp_weights_path;
    fprintf(stderr, "[inkd-mtp] Loading MTP weights from %s\n", mtp_path.c_str());
    ms.open_file(mtp_path, 0, true);
    auto get_ptr = [&](const std::string& k) -> const uint8_t* { return ms.data_ptr(ms.tensors.at(k)); };
    auto upload_raw = [&](const std::string& k, void** dst) {
        const auto& ti = ms.tensors.at(k);
        INKD_CUDA_CHECK(cudaMalloc(dst, ti.nbytes()));
        INKD_CUDA_CHECK(cudaMemcpy(*dst, ms.data_ptr(ti), ti.nbytes(), cudaMemcpyHostToDevice));
    };

    // Convert fuse_weight (6, 8) BF16 -> row-wise SOFTMAX F32 for tf_ink2_dsp_mix (matches dspark.zig:155-169!)
    const uint16_t* fw_bf = reinterpret_cast<const uint16_t*>(get_ptr("fuse_weight"));
    float fw_f32[48];
    for (int f = 0; f < 6; ++f) {
        float peak = -1e30f;
        for (int j = 0; j < 8; ++j) {
            uint32_t u = static_cast<uint32_t>(fw_bf[f * 8 + j]) << 16;
            float v;
            std::memcpy(&v, &u, 4);
            fw_f32[f * 8 + j] = v;
            if (v > peak) peak = v;
        }
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            fw_f32[f * 8 + j] = std::exp(fw_f32[f * 8 + j] - peak);
            sum += fw_f32[f * 8 + j];
        }
        for (int j = 0; j < 8; ++j) fw_f32[f * 8 + j] /= sum;
    }
    INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fuse_alpha, 48 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMemcpy(mtp.d_fuse_alpha, fw_f32, 48 * sizeof(float), cudaMemcpyHostToDevice));

    upload_raw("mask_embed", reinterpret_cast<void**>(&mtp.d_mask_embed));
    upload_raw("norm.weight", reinterpret_cast<void**>(&mtp.d_norm));
    upload_raw("markov_head.dflare_norm.weight", reinterpret_cast<void**>(&mtp.d_markov_dflare));
    upload_raw("markov_head.hidden_out.weight", reinterpret_cast<void**>(&mtp.d_hidden_out_w));
    upload_raw("markov_head.hidden_out.bias", reinterpret_cast<void**>(&mtp.d_hidden_out_b));
    upload_raw("markov_head.markov_w1.weight", reinterpret_cast<void**>(&mtp.d_markov_w1));
    upload_raw("markov_head.rnn_proj.weight", reinterpret_cast<void**>(&mtp.d_rnn_proj_w));
    upload_raw("markov_head.rnn_proj.bias", reinterpret_cast<void**>(&mtp.d_rnn_proj_b));

    // Optional 100% Lossless Permuted Hot-Vocab Draft Head (--mtp-hot-vocab <N_or_path>):
    //   - Selects V_hot active tokens (all bytes 0..255 + all special tokens 199998..200057 + top-L2-norm
    //     rows of markov_w1, or custom file IDs), packs compact NVFP4/FP8 unembed_hot + compact d_fold_hot + d_fbias_hot,
    //     and skips allocating the 97.7 MiB full-vocab d_fold! Target verification STILL uses full 200,058 unembed!
    std::vector<int> hot_ids;
    if (!cfg.mtp_hot_vocab.empty() && cfg.mtp_hot_vocab != "0" && cfg.mtp_hot_vocab != "off" && cfg.mtp_hot_vocab != "none") {
        const uint16_t* mw1 = reinterpret_cast<const uint16_t*>(get_ptr("markov_head.markov_w1.weight"));
        std::vector<float> w1_norm2(UNPADDED_VOCAB, 0.0f);
        for (int v = 0; v < UNPADDED_VOCAB; ++v) {
            const uint16_t* row = mw1 + static_cast<size_t>(v) * MTP_RANK;
            float s = 0.0f;
            for (int c = 0; c < MTP_RANK; ++c) {
                uint32_t u = static_cast<uint32_t>(row[c]) << 16;
                float fv;
                std::memcpy(&fv, &u, sizeof(float));
                s += fv * fv;
            }
            w1_norm2[v] = s;
        }
        bool is_int = true;
        for (char c : cfg.mtp_hot_vocab) {
            if (c < '0' || c > '9') { is_int = false; break; }
        }
        std::vector<uint8_t> picked(UNPADDED_VOCAB, 0);
        auto add_id = [&](int id) {
            if (id >= 0 && id < UNPADDED_VOCAB && !picked[id]) {
                picked[id] = 1;
                hot_ids.push_back(id);
            }
        };
        int target_v = 0;
        if (is_int) {
            target_v = std::stoi(cfg.mtp_hot_vocab);
            target_v = std::max(512, std::min(UNPADDED_VOCAB, target_v));
            target_v = (target_v / 128) * 128;
            for (int v = 0; v < 256; ++v) add_id(v);
            for (int v = 199998; v < UNPADDED_VOCAB; ++v) add_id(v);
        } else {
            std::ifstream hfs(cfg.mtp_hot_vocab);
            if (!hfs) throw std::runtime_error("Cannot open --mtp-hot-vocab file: " + cfg.mtp_hot_vocab);
            int tid = 0;
            while (hfs >> tid) add_id(tid);
            if (hot_ids.empty()) throw std::runtime_error("Empty --mtp-hot-vocab file: " + cfg.mtp_hot_vocab);
            target_v = std::min(UNPADDED_VOCAB, static_cast<int>(((hot_ids.size() + 127) / 128) * 128));
            if (target_v > UNPADDED_VOCAB) target_v = (UNPADDED_VOCAB / 128) * 128;
        }
        if (static_cast<int>(hot_ids.size()) < target_v) {
            std::vector<int> rem;
            rem.reserve(UNPADDED_VOCAB - hot_ids.size());
            for (int v = 0; v < UNPADDED_VOCAB; ++v) {
                if (!picked[v]) rem.push_back(v);
            }
            const int need = target_v - static_cast<int>(hot_ids.size());
            if (need < static_cast<int>(rem.size())) {
                std::nth_element(rem.begin(), rem.begin() + need, rem.end(), [&](int a, int b) {
                    if (w1_norm2[a] != w1_norm2[b]) return w1_norm2[a] > w1_norm2[b];
                    return a < b;
                });
                rem.resize(need);
            }
            for (int v : rem) add_id(v);
        } else if (static_cast<int>(hot_ids.size()) > target_v) {
            hot_ids.resize(target_v);
        }
        std::sort(hot_ids.begin(), hot_ids.end());
        mtp.hot_vocab_size = static_cast<int>(hot_ids.size());
        INKD_CUDA_CHECK(cudaMalloc(&mtp.d_hot_vocab_ids, static_cast<size_t>(mtp.hot_vocab_size) * sizeof(int)));
        INKD_CUDA_CHECK(cudaMemcpy(mtp.d_hot_vocab_ids, hot_ids.data(),
                                   static_cast<size_t>(mtp.hot_vocab_size) * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> full_to_hot(UNPADDED_VOCAB, -1);
        for (int h = 0; h < mtp.hot_vocab_size; ++h) {
            const int fv = hot_ids[static_cast<size_t>(h)];
            if (fv >= 0 && fv < UNPADDED_VOCAB) full_to_hot[static_cast<size_t>(fv)] = h;
        }
        INKD_CUDA_CHECK(cudaMalloc(&mtp.d_full_to_hot, static_cast<size_t>(UNPADDED_VOCAB) * sizeof(int)));
        INKD_CUDA_CHECK(cudaMemcpy(mtp.d_full_to_hot, full_to_hot.data(),
                                   static_cast<size_t>(UNPADDED_VOCAB) * sizeof(int), cudaMemcpyHostToDevice));
    }
    // Allocate compact (~1 MiB) stochastic q_draft distribution scratch for lossless min(1, p/q) MTP sampling!
    {
        const int dv = (mtp.hot_vocab_size > 0) ? mtp.hot_vocab_size
                     : ((cfg.mtp_vocab_cut > 0 && cfg.mtp_vocab_cut < UNPADDED_VOCAB) ? cfg.mtp_vocab_cut : UNPADDED_VOCAB);
        if (dv <= 65536) {
            mtp_draft_q_v = dv;
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_draft_q, static_cast<size_t>(MTP_BLOCK) * dv * sizeof(float)));
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_draft_q_tok, static_cast<size_t>(MTP_BLOCK) * sizeof(float)));
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_draft_params, static_cast<size_t>(MTP_BLOCK) * sizeof(SlotSampleParams)));
            INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_draft_params_pin, static_cast<size_t>(MTP_BLOCK) * sizeof(SlotSampleParams), cudaHostAllocDefault));
        }
    }

    // Fold phi = unembed @ hidden_out.weight ([V_fold, 256] BF16) and fbias = unembed @ hidden_out.bias!
    const int fold_v = (mtp.hot_vocab_size > 0) ? mtp.hot_vocab_size : UNPADDED_VOCAB;
    INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold, static_cast<size_t>(fold_v) * MTP_RANK * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fbias, static_cast<size_t>(fold_v) * sizeof(uint16_t)));
    {
        float alpha = 1.0f, beta = 0.0f;
        INKD_CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));
        // Disable split-K transiently during 1-time startup fold so tiled (nv=4096) matches untiled BIT-FOR-BIT!
        if (d_cublas_ws) INKD_CUBLAS_CHECK(cublasSetWorkspace(cublas, d_cublas_ws, 0));
        if (mtp.hot_vocab_size > 0) {
            if (unembed_shard_path.empty()) {
                throw std::runtime_error("Missing unembed_shard_path for --mtp-hot-vocab build");
            }
            int ufd = ::open(unembed_shard_path.c_str(), O_RDONLY);
            if (ufd < 0) throw std::runtime_error("Cannot reopen unembed shard: " + unembed_shard_path);
            constexpr int kReadTile = 4096;
            std::vector<uint16_t> h_u_tile(static_cast<size_t>(kReadTile) * H);
            std::vector<uint16_t> h_u_hot(static_cast<size_t>(fold_v) * H);
            size_t h_cursor = 0;
            for (int v0 = 0; v0 < UNPADDED_VOCAB && h_cursor < hot_ids.size(); v0 += kReadTile) {
                const int nv = std::min(kReadTile, UNPADDED_VOCAB - v0);
                if (hot_ids[h_cursor] >= v0 + nv) continue;
                const size_t nb = static_cast<size_t>(nv) * H * sizeof(uint16_t);
                size_t foff = unembed_file_off + static_cast<size_t>(v0) * H * sizeof(uint16_t);
                uint8_t* dst = reinterpret_cast<uint8_t*>(h_u_tile.data());
                size_t rem = nb;
                while (rem > 0) {
                    ssize_t r = ::pread(ufd, dst, rem, static_cast<off_t>(foff));
                    if (r <= 0) {
                        ::close(ufd);
                        throw std::runtime_error("pread failed while gathering hot-vocab unembed");
                    }
                    dst += r; foff += static_cast<size_t>(r); rem -= static_cast<size_t>(r);
                }
                while (h_cursor < hot_ids.size() && hot_ids[h_cursor] < v0 + nv) {
                    const int local_v = hot_ids[h_cursor] - v0;
                    std::memcpy(h_u_hot.data() + h_cursor * H,
                                h_u_tile.data() + static_cast<size_t>(local_v) * H,
                                static_cast<size_t>(H) * sizeof(uint16_t));
                    ++h_cursor;
                }
            }
#ifdef __linux__
            posix_fadvise(ufd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(ufd);
            h_u_tile.clear();
            h_u_tile.shrink_to_fit();

            const DenseFormat hot_fmt = (cfg.mtp_fmt == DenseFormat::NVFP4 || cfg.mtp_fmt == DenseFormat::FP8 || cfg.mtp_fmt == DenseFormat::BF16)
                                        ? cfg.mtp_fmt : DenseFormat::FP8;
            make_linear(h_u_hot.data(), fold_v, H, hot_fmt, mtp.unembed_hot);

            constexpr int kFoldTile = 4096;
            uint16_t* d_u_tile = nullptr;
            INKD_CUDA_CHECK(cudaMalloc(&d_u_tile, static_cast<size_t>(kFoldTile) * H * sizeof(uint16_t)));
            for (int v0 = 0; v0 < fold_v; v0 += kFoldTile) {
                const int nv = std::min(kFoldTile, fold_v - v0);
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_u_tile, h_u_hot.data() + static_cast<size_t>(v0) * H,
                                                static_cast<size_t>(nv) * H * sizeof(uint16_t),
                                                cudaMemcpyHostToDevice, compute_stream));
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    MTP_RANK, nv, H, &alpha,
                    mtp.d_hidden_out_w, CUDA_R_16BF, MTP_RANK,
                    d_u_tile, CUDA_R_16BF, H, &beta,
                    mtp.d_fold + static_cast<size_t>(v0) * MTP_RANK, CUDA_R_16BF, MTP_RANK,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    nv, 1, H, &alpha,
                    d_u_tile, CUDA_R_16BF, H,
                    mtp.d_hidden_out_b, CUDA_R_16BF, H, &beta,
                    mtp.d_fbias + v0, CUDA_R_16BF, nv,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            }
            cudaFree(d_u_tile);
            const double full_fold_mib = (static_cast<double>(UNPADDED_VOCAB) * (MTP_RANK + 1) * 2.0) / double(1ull << 20);
            const double hot_u_mib = mtp.unembed_hot.vram_bytes() / double(1ull << 20);
            const double hot_fold_mib = (static_cast<double>(fold_v) * (MTP_RANK + 1) * 2.0) / double(1ull << 20);
            const char* hfmt_s = (hot_fmt == DenseFormat::NVFP4) ? "NVFP4" : ((hot_fmt == DenseFormat::FP8) ? "FP8" : "BF16");
            fprintf(stderr, "[inkd-mtp] Hot-Vocab Draft Head: V_hot=%d (%s unembed=%.1f MiB, fold=%.1f MiB, net_vram=%+.1f MiB vs full fold)\n",
                    fold_v, hfmt_s, hot_u_mib, hot_fold_mib, hot_u_mib + hot_fold_mib - full_fold_mib);
        } else if (unembed.d_bf16) {
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                MTP_RANK, UNPADDED_VOCAB, H, &alpha,
                mtp.d_hidden_out_w, CUDA_R_16BF, MTP_RANK,
                unembed.d_bf16, CUDA_R_16BF, H, &beta,
                mtp.d_fold, CUDA_R_16BF, MTP_RANK,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                UNPADDED_VOCAB, 1, H, &alpha,
                unembed.d_bf16, CUDA_R_16BF, H,
                mtp.d_hidden_out_b, CUDA_R_16BF, H, &beta,
                mtp.d_fbias, CUDA_R_16BF, UNPADDED_VOCAB,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        } else {
            if (unembed_shard_path.empty()) {
                throw std::runtime_error("Missing unembed_shard_path for tiled MTP phi folding");
            }
            int ufd = ::open(unembed_shard_path.c_str(), O_RDONLY);
            if (ufd < 0) throw std::runtime_error("Cannot reopen unembed shard: " + unembed_shard_path);
            constexpr int kFoldTile = 4096;  // 4096 * 4608 * 2 = 36.0 MiB transient VRAM!
            uint16_t* d_u_tile = nullptr;
            INKD_CUDA_CHECK(cudaMalloc(&d_u_tile, static_cast<size_t>(kFoldTile) * H * sizeof(uint16_t)));
            std::vector<uint16_t> h_u_tile(static_cast<size_t>(kFoldTile) * H);
            for (int v0 = 0; v0 < UNPADDED_VOCAB; v0 += kFoldTile) {
                const int nv = std::min(kFoldTile, UNPADDED_VOCAB - v0);
                const size_t nb = static_cast<size_t>(nv) * H * sizeof(uint16_t);
                size_t foff = unembed_file_off + static_cast<size_t>(v0) * H * sizeof(uint16_t);
                uint8_t* dst = reinterpret_cast<uint8_t*>(h_u_tile.data());
                size_t rem = nb;
                while (rem > 0) {
                    ssize_t r = ::pread(ufd, dst, rem, static_cast<off_t>(foff));
                    if (r <= 0) {
                        cudaFree(d_u_tile);
                        ::close(ufd);
                        throw std::runtime_error("pread failed while tiling unembed for MTP fold");
                    }
                    dst += r; foff += static_cast<size_t>(r); rem -= static_cast<size_t>(r);
                }
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_u_tile, h_u_tile.data(), nb, cudaMemcpyHostToDevice, compute_stream));
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    MTP_RANK, nv, H, &alpha,
                    mtp.d_hidden_out_w, CUDA_R_16BF, MTP_RANK,
                    d_u_tile, CUDA_R_16BF, H, &beta,
                    mtp.d_fold + static_cast<size_t>(v0) * MTP_RANK, CUDA_R_16BF, MTP_RANK,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    nv, 1, H, &alpha,
                    d_u_tile, CUDA_R_16BF, H,
                    mtp.d_hidden_out_b, CUDA_R_16BF, H, &beta,
                    mtp.d_fbias + v0, CUDA_R_16BF, nv,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            }
            cudaFree(d_u_tile);
#ifdef __linux__
            posix_fadvise(ufd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(ufd);
        }
        if (d_cublas_ws) INKD_CUBLAS_CHECK(cublasSetWorkspace(cublas, d_cublas_ws, 32ull << 20));
        // Free folded-away hidden_out weight & bias immediately (never read at runtime -> saves 2.26 MiB VRAM!)
        if (mtp.d_hidden_out_w) { cudaFree(mtp.d_hidden_out_w); mtp.d_hidden_out_w = nullptr; }
        if (mtp.d_hidden_out_b) { cudaFree(mtp.d_hidden_out_b); mtp.d_hidden_out_b = nullptr; }
        // Optional FP8 quantization of folded phi (frees BF16 d_fold immediately once FP8 is built!)
        if (cfg.fold_fp8 && cfg.mtp_fmt != DenseFormat::BF16) {
            INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold_fp8, static_cast<size_t>(fold_v) * MTP_RANK * sizeof(__nv_fp8_e4m3)));
            INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold_s, static_cast<size_t>(fold_v) * sizeof(float)));
            ink_quantize_fp8_rowwise<<<fold_v, 256, 0, compute_stream>>>(mtp.d_fold, mtp.d_fold_fp8, mtp.d_fold_s, fold_v, MTP_RANK);
            INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            cudaFree(mtp.d_fold);
            mtp.d_fold = nullptr;
        }
    }

    size_t vbytes = 0;
    for (int l = 0; l < MTP_LAYERS; ++l) {
        auto& ml = mtp.layers[l];
        ml.is_global = (l == 2);
        auto pfx = "layers." + std::to_string(l) + ".";
        upload_raw(pfx + "dflare_norm.weight", reinterpret_cast<void**>(&ml.d_dflare_norm));
        upload_raw(pfx + "input_layernorm.weight", reinterpret_cast<void**>(&ml.d_input_norm));
        upload_raw(pfx + "post_attention_layernorm.weight", reinterpret_cast<void**>(&ml.d_post_norm));
        upload_raw(pfx + "self_attn.q_norm.weight", reinterpret_cast<void**>(&ml.d_q_norm));
        upload_raw(pfx + "self_attn.k_norm.weight", reinterpret_cast<void**>(&ml.d_k_norm));
        upload_raw(pfx + "self_attn.k_norm_ctx.weight", reinterpret_cast<void**>(&ml.d_k_norm_ctx));

        auto concat_mtp = [&](const std::vector<std::pair<std::string, int>>& parts) {
            int tot_n = 0;
            for (const auto& pr : parts) tot_n += pr.second;
            std::vector<uint16_t> buf(static_cast<size_t>(tot_n) * H);
            size_t off = 0;
            for (const auto& pr : parts) {
                size_t cnt = static_cast<size_t>(pr.second) * H;
                std::memcpy(buf.data() + off, get_ptr(pfx + pr.first), cnt * sizeof(uint16_t));
                off += cnt;
            }
            return buf;
        };
        auto qkv_buf = concat_mtp({
            {"self_attn.q_proj.weight", Q_DIM}, {"self_attn.k_proj.weight", KV_DIM}, {"self_attn.v_proj.weight", KV_DIM}});
        make_linear(qkv_buf.data(), Q_DIM + 2 * KV_DIM, H, cfg.mtp_fmt, ml.qkv_proj);
        auto ctx_buf = concat_mtp({
            {"self_attn.k_proj_ctx.weight", KV_DIM}, {"self_attn.v_proj_ctx.weight", KV_DIM}});
        make_linear(ctx_buf.data(), 2 * KV_DIM, H, cfg.mtp_fmt, ml.ctx_kv_proj);
        make_linear(reinterpret_cast<const uint16_t*>(get_ptr(pfx + "self_attn.o_proj.weight")), H, Q_DIM, cfg.mtp_fmt, ml.o_proj);
        auto gu_buf = concat_mtp({
            {"mlp.gate_proj.weight", MTP_INTER}, {"mlp.up_proj.weight", MTP_INTER}});
        make_linear(gu_buf.data(), 2 * MTP_INTER, H, cfg.mtp_fmt, ml.gu_proj);
        make_linear(reinterpret_cast<const uint16_t*>(get_ptr(pfx + "mlp.down_proj.weight")), H, MTP_INTER, cfg.mtp_fmt, ml.down_proj);

        vbytes += ml.qkv_proj.vram_bytes() + ml.ctx_kv_proj.vram_bytes() + ml.o_proj.vram_bytes() +
                  ml.gu_proj.vram_bytes() + ml.down_proj.vram_bytes();
    }
    mtp.loaded = true;
    mtp.fmt = cfg.mtp_fmt;
    mtp.vram_bytes = vbytes;
    ms.close_and_drop();
#ifdef __linux__
    malloc_trim(0);
#endif
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkd-mtp] Loaded 5L Block-8 DSpark drafter (fmt=%d, %.2f GiB linear VRAM, page cache dropped) in %.1fs\n",
            static_cast<int>(cfg.mtp_fmt), vbytes / double(1ull << 30), dt);
}

void InklingEngine::load_dsa_weights() {
    if (cfg.dsa_weights_path.empty()) return;
    FILE* fp = fopen(cfg.dsa_weights_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open DSA weights: " + cfg.dsa_weights_path);
    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, fp) != 8) {
        fclose(fp);
        throw std::runtime_error("Truncated DSA weights header");
    }
    if (hdr[0] != 0x494E4B44u || hdr[1] != 1u || hdr[2] != 8u || hdr[3] != 8u ||
        hdr[4] != 6u || hdr[5] != 128u || hdr[6] != static_cast<uint32_t>(kDsaR)) {
        fclose(fp);
        throw std::runtime_error("Invalid DSA weights header mismatch");
    }
    const size_t n_wk = static_cast<size_t>(KV_HEADS) * HEAD_DIM * kDsaR;
    const size_t n_wq = static_cast<size_t>(Q_HEADS) * HEAD_DIM * kDsaR;
    const size_t n_h = Q_HEADS;
    std::vector<float> buf_wk(n_wk), buf_wq(n_wq), buf_a(n_h), buf_b(n_h);
    size_t tot_bytes = 0;
    for (int g = 0; g < 8; ++g) {
        if (fread(buf_wk.data(), sizeof(float), n_wk, fp) != n_wk ||
            fread(buf_wq.data(), sizeof(float), n_wq, fp) != n_wq ||
            fread(buf_a.data(), sizeof(float), n_h, fp) != n_h ||
            fread(buf_b.data(), sizeof(float), n_h, fp) != n_h) {
            fclose(fp);
            throw std::runtime_error("Truncated DSA weights payload at global layer " + std::to_string(g));
        }
        INKD_CUDA_CHECK(cudaMalloc(&d_dsa_wk[g], n_wk * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_dsa_wq[g], n_wq * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_dsa_alpha[g], n_h * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_dsa_qb[g], n_h * sizeof(float)));
        INKD_CUDA_CHECK(cudaMemcpy(d_dsa_wk[g], buf_wk.data(), n_wk * sizeof(float), cudaMemcpyHostToDevice));
        INKD_CUDA_CHECK(cudaMemcpy(d_dsa_wq[g], buf_wq.data(), n_wq * sizeof(float), cudaMemcpyHostToDevice));
        INKD_CUDA_CHECK(cudaMemcpy(d_dsa_alpha[g], buf_a.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        INKD_CUDA_CHECK(cudaMemcpy(d_dsa_qb[g], buf_b.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        tot_bytes += (n_wk + n_wq + 2 * n_h) * sizeof(float);
    }
    fclose(fp);
    dsa_enabled = true;
    fprintf(stderr, "[inkd-dsa] Loaded 8-layer GQA-8 r=%d LSE Lightning Indexer (%.2f MiB VRAM, top_k=%d + W_sink=%d + W_local=%d) from %s\n",
            kDsaR, tot_bytes / double(1ull << 20), cfg.dsa_topk, kDsaWSink, kDsaWLocal, cfg.dsa_weights_path.c_str());
}

void InklingEngine::load_shared_experts() {
    if (cfg.shared_experts_path.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    MappedSafetensors ms;
    ms.open_file(cfg.shared_experts_path, 0, true);
    int k_eff = 6;
    auto mit = ms.metadata.find("k_eff");
    if (mit != ms.metadata.end() && !mit->second.empty()) {
        k_eff = std::stoi(mit->second);
    }
    if (k_eff != 6 && k_eff != 8) {
        throw std::runtime_error("Unsupported shared_experts k_eff=" + std::to_string(k_eff) + " (expected 6 or 8)");
    }
    shared_experts.k_eff = k_eff;
    shared_experts.fmt = cfg.shared_fmt;
    shared_experts.vram_bytes = 0;

    std::vector<uint16_t> h_gu(static_cast<size_t>(2 * kInter) * H);
    const size_t half_el = static_cast<size_t>(kInter) * H;
    double r_sum = 0.0;
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        const auto& tg = ms.tensors.at(pfx + "shared_gate_proj.weight");
        const auto& tu = ms.tensors.at(pfx + "shared_up_proj.weight");
        const auto& td = ms.tensors.at(pfx + "shared_down_proj.weight");
        const auto& tr = ms.tensors.at(pfx + "routed_scale");
        std::memcpy(h_gu.data(), ms.data_ptr(tg), half_el * sizeof(uint16_t));
        std::memcpy(h_gu.data() + half_el, ms.data_ptr(tu), half_el * sizeof(uint16_t));
        make_linear(h_gu.data(), 2 * kInter, H, shared_experts.fmt, shared_experts.gu_proj[l]);
        make_linear(reinterpret_cast<const uint16_t*>(ms.data_ptr(td)), H, kInter, shared_experts.fmt, shared_experts.down_proj[l]);
        float rs = 6.0f;
        std::memcpy(&rs, ms.data_ptr(tr), sizeof(float));
        shared_experts.routed_scale[l] = rs;
        r_sum += rs;
        shared_experts.vram_bytes += shared_experts.gu_proj[l].vram_bytes() + shared_experts.down_proj[l].vram_bytes();
    }
    shared_experts.scratch_cap_rows = std::max(cfg.max_batch_rows, 256);
    shared_experts.scratch_tile_rows = std::min(shared_experts.scratch_cap_rows, SharedExpertsState::kSharedTileRows);
    INKD_CUDA_CHECK(cudaMalloc(&shared_experts.d_sh_gu, static_cast<size_t>(shared_experts.scratch_tile_rows) * (2 * kInter) * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&shared_experts.d_sh_mid, static_cast<size_t>(shared_experts.scratch_tile_rows) * kInter * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&shared_experts.d_sh_out, static_cast<size_t>(shared_experts.scratch_cap_rows) * H * sizeof(uint16_t)));
    shared_experts.active = true;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkd-shared] Loaded 48L Grafted Shared Experts (k_eff=%d, fmt=%d, mean_routed_scale=%.3f, %.2f GiB VRAM) from %s in %.2fs\n",
            shared_experts.k_eff, static_cast<int>(shared_experts.fmt), r_sum / kNumLayers,
            shared_experts.vram_bytes / double(1ull << 30), cfg.shared_experts_path.c_str(), dt);
}

void InklingEngine::load_steer_vectors() {
    if (cfg.steer_vec_path.empty()) return;
    const size_t n_floats = static_cast<size_t>(kNumLayers) * H;
    const size_t n_bytes = n_floats * sizeof(float);
    FILE* fp = fopen(cfg.steer_vec_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open steer vec file: " + cfg.steer_vec_path);
    std::vector<float> h_vecs(n_floats);
    const size_t got = fread(h_vecs.data(), 1, n_bytes, fp);
    fclose(fp);
    if (got != n_bytes) {
        throw std::runtime_error("Steer vec size mismatch (expected " + std::to_string(n_bytes) +
                                 " bytes, got " + std::to_string(got) + ")");
    }
    INKD_CUDA_CHECK(cudaMalloc(&d_steer_vecs, n_bytes));
    INKD_CUDA_CHECK(cudaMemcpy(d_steer_vecs, h_vecs.data(), n_bytes, cudaMemcpyHostToDevice));
    INKD_CUDA_CHECK(cudaMalloc(&d_steer_scales, kNumLayers * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_steer_mode, sizeof(int)));
    steer_loaded = true;
    set_steer(cfg.steer_scale, cfg.steer_l0, cfg.steer_l1, cfg.steer_mode);
    fprintf(stderr, "[inkd-steer] Loaded 48L steering vectors (%.1f KiB) from %s (scale=%.3f layers=%d..%d mode=%d)\n",
            n_bytes / 1024.0, cfg.steer_vec_path.c_str(), cfg.steer_scale, cfg.steer_l0, cfg.steer_l1, cfg.steer_mode);
}

void InklingEngine::set_steer(float scale, int l0, int l1, int mode) {
    cfg.steer_scale = scale;
    cfg.steer_l0 = std::max(0, std::min(kNumLayers - 1, l0));
    cfg.steer_l1 = std::max(0, std::min(kNumLayers - 1, l1));
    cfg.steer_mode = mode;
    if (!steer_loaded) return;
    float h_scales[kNumLayers];
    for (int l = 0; l < kNumLayers; ++l) {
        h_scales[l] = (l >= cfg.steer_l0 && l <= cfg.steer_l1) ? scale : 0.0f;
    }
    INKD_CUDA_CHECK(cudaMemcpy(d_steer_scales, h_scales, sizeof(h_scales), cudaMemcpyHostToDevice));
    INKD_CUDA_CHECK(cudaMemcpy(d_steer_mode, &cfg.steer_mode, sizeof(int), cudaMemcpyHostToDevice));
}

void InklingEngine::clear_bank1_graph_caches() {
    for (auto it = layer_graph_cache.begin(); it != layer_graph_cache.end(); ) {
        if (((it->first >> 62) & 1ull) != 0ull) {
            if (it->second) cudaGraphExecDestroy(it->second);
            it = layer_graph_cache.erase(it);
        } else {
            ++it;
        }
    }
}

void InklingEngine::clear_graph_caches() {
    for (auto& kv : layer_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    layer_graph_cache.clear();
    for (auto& kv : final_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    final_graph_cache.clear();
    for (auto& kv : mtp_markov_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    mtp_markov_graph_cache.clear();
    for (auto& kv : mtp_draft_graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    mtp_draft_graph_cache.clear();
}

int InklingEngine::next_kv_tier(int needed_pos) const {
    const int cap = (max_context_limit > 0) ? max_context_limit : ((cfg.max_context + 63) / 64) * 64;
    int r = std::max(64, global_ring);
    while (r < needed_pos && r < cap) {
        if (r > cap / 2) {
            r = cap;
            break;
        }
        r *= 2;
    }
    r = std::min(cap, ((r + 63) / 64) * 64);
    if (r < needed_pos) {
        r = std::min(cap, ((needed_pos + 63) / 64) * 64);
    }
    return r;
}

size_t InklingEngine::estimate_global_kv_bytes(int ring_cap) const {
    const int ns = std::max(1, num_slots);
    const size_t g_elems = static_cast<size_t>(KV_HEADS) * ring_cap * HEAD_DIM;
    const size_t g_sf_elems = static_cast<size_t>(KV_HEADS) * ring_cap;
    const size_t d_ik_elems = static_cast<size_t>(KV_HEADS) * ring_cap * kDsaR;
    const int d_blks = (ring_cap / kDsaPrefixBlk) + 2;
    const size_t d_sum_elems = static_cast<size_t>(KV_HEADS) * d_blks * HEAD_DIM;
    size_t tot = 0;
    for (int g = 0; g < 8; ++g) {
        if (!shadow_kv_active) {
            if (cfg.kv_fp8) {
                tot += 2ull * static_cast<size_t>(ns) * g_elems * sizeof(__nv_fp8_e4m3);
                tot += 2ull * static_cast<size_t>(ns) * g_sf_elems * sizeof(half);
            } else {
                tot += 2ull * static_cast<size_t>(ns) * g_elems * sizeof(uint16_t);
            }
        }
        if (dsa_enabled) {
            tot += static_cast<size_t>(ns) * d_ik_elems * sizeof(__nv_fp8_e4m3);
            tot += static_cast<size_t>(ns) * g_sf_elems * sizeof(half);
            tot += 2ull * static_cast<size_t>(ns) * d_sum_elems * sizeof(float);
        }
    }
    if (shadow_kv_active) {
        tot += ShadowKvManager::estimate_vram_bytes(ring_cap, cfg.shadow_kv_cache_tokens);
    }
    if (cfg.enable_mtp) {
        const int mtp_l2_ring = shadow_kv_active ? (kMtpShadowGlobalWin + MTP_BLOCK) : (ring_cap + MTP_BLOCK);
        tot += 2ull * static_cast<size_t>(mtp_l2_ring) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
    }
    return tot;
}

size_t InklingEngine::compute_shared_arena_bytes(int ring_cap, int& out_dsa_m_tile, size_t& out_max_attn_chunks) const {
    auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const int R = cfg.max_batch_rows;
    const int P = R * kTopK;
    const int ns = std::max(1, num_slots);
    {
        const size_t row_sc_bytes = static_cast<size_t>(KV_HEADS) * ring_cap * sizeof(uint16_t);
        const size_t sc_cap = (R >= 8192) ? (512ull << 20) : ((R >= 4096) ? (256ull << 20) : (128ull << 20));
        const size_t max_tiles = (row_sc_bytes > 0) ? (sc_cap / row_sc_bytes) : 128ull;
        out_dsa_m_tile = std::max(16, std::min(128, static_cast<int>(max_tiles & ~15ull)));
    }
    const size_t max_sub = static_cast<size_t>((ring_cap + 1023) / 1024);
    const size_t max_fld = static_cast<size_t>((ring_cap + 16383) / 16384);
    out_max_attn_chunks = std::max<size_t>(8, std::max<size_t>(max_fld, max_sub));
    const bool use_custom_global_attn = dsa_enabled || cfg.kv_fp8;
    // Custom global FP8/DSA decode uses n_splits <= 8 (6144 slots), SWA decode uses 6 (4608 slots),
    // and FP8+DSA prefill v2 Phase 1 uses dsa_m_tile * Q_HEADS (<= 6144 slots) — saves ~381 MiB at 1M!
    const size_t part_slots = use_custom_global_attn
        ? std::max<size_t>(static_cast<size_t>(16) * Q_HEADS * 8,
                           static_cast<size_t>(out_dsa_m_tile) * Q_HEADS)
        : std::max<size_t>(static_cast<size_t>(16) * Q_HEADS * std::max<size_t>(6, max_sub),
                           static_cast<size_t>(R) * Q_HEADS * max_fld);

    const size_t sz_arout   = al256(static_cast<size_t>(3) * R * H * sizeof(uint16_t));
    const size_t sz_gate    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_qprep   = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_relprep = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attout  = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_sink    = al256(static_cast<size_t>(R) * Q_HEADS * sizeof(uint16_t));
    const size_t A_keep     = sz_arout + sz_gate + sz_qprep + sz_relprep + sz_attout + sz_sink;

    const size_t sz_qkvrg   = al256(static_cast<size_t>(R) * 15104 * sizeof(uint16_t));
    const size_t sz_qraw    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_kraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_kconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_relraw  = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attdns  = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));
    const size_t sz_kdyn    = al256(static_cast<size_t>(R) * 32 * sizeof(float));
    const size_t sz_vdyn    = al256(static_cast<size_t>(R) * 32 * sizeof(float));
    const size_t A_pre      = sz_qkvrg + sz_qraw + sz_kraw + sz_vraw + sz_kconv + sz_vconv + sz_relraw + sz_attdns + sz_kdyn + sz_vdyn;
    const size_t A_base     = A_keep + A_pre;

    const size_t sz_r1_guard = 32768ull;
    const int rt_rows       = cfg.kv_fp8 ? std::max(16, ns) : R;
    const size_t sz_reltab  = al256(static_cast<size_t>(rt_rows) * Q_HEADS * REL_EXTENT * sizeof(uint16_t));
    const size_t sz_parto   = al256(part_slots * HEAD_DIM * sizeof(float));
    const size_t sz_partml  = al256(part_slots * sizeof(float2));
    const size_t sz_dsa_iq  = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * kDsaR * sizeof(__nv_fp8_e4m3)) : 0;
    const size_t sz_dsa_iqs = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * sizeof(float)) : 0;
    const size_t sz_dsa_sc  = dsa_enabled ? al256(static_cast<size_t>(out_dsa_m_tile) * KV_HEADS * ring_cap * sizeof(uint16_t)) : 0;
    const size_t sz_dsa_tk  = dsa_enabled ? al256(static_cast<size_t>(out_dsa_m_tile) * KV_HEADS * cfg.dsa_topk * sizeof(int)) : 0;
    const size_t A_sub_attn = sz_reltab + sz_parto + sz_partml + sz_dsa_iq + sz_dsa_iqs + sz_dsa_sc + sz_dsa_tk;

    const bool need_deq = (cfg.dense_fmt != DenseFormat::BF16) || (cfg.enable_mtp && cfg.mtp_fmt != DenseFormat::BF16);
    const size_t sz_x_fp8    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(__nv_fp8_e4m3));
    const size_t sz_x_fp8_s  = al256(static_cast<size_t>(R) * sizeof(float));
    const size_t sz_x_mxfp8s = al256(ink_mxfp8_scale_bytes(R, Q_DIM));
    const size_t sz_fp8_lt   = sz_x_fp8 + sz_x_fp8_s + sz_x_mxfp8s;
    const size_t sz_deq = need_deq ? std::max(al256(static_cast<size_t>(15104) * H * sizeof(uint16_t)), sz_fp8_lt) : 0;

    const size_t sz_rtr   = al256(static_cast<size_t>(R) * kNumExperts * sizeof(float));
    const size_t sz_ex0   = std::max(sz_rtr, al256(static_cast<size_t>(P) * H * sizeof(half)));
    const size_t sz_ex1   = al256(static_cast<size_t>(P) * H * sizeof(half));
    const size_t sz_mlpn  = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));
    const size_t sz_exd   = std::max(sz_mlpn, al256(static_cast<size_t>(P) * kInter * sizeof(half)));
    const size_t sz_z_gu  = al256(static_cast<size_t>(2) * 4 * 16 * kTopK * kInter * sizeof(float));
    const size_t sz_z_dn  = al256(static_cast<size_t>(4) * 16 * kTopK * H * sizeof(float));
    const size_t sz_exy   = std::max(al256(static_cast<size_t>(256 * kTopK) * H * sizeof(float)), sz_z_gu + sz_z_dn);
    const size_t sz_mlpo  = al256(static_cast<size_t>(R) * H * sizeof(float));
    const size_t sz_mlpo_small_guard = al256(static_cast<size_t>(std::min(R, 256)) * H * sizeof(float));
    const size_t B_tail   = std::max(sz_mlpo, sz_mlpo_small_guard + sz_exy);
    const size_t B_total  = sz_ex0 + sz_ex1 + sz_exd + B_tail;

    const size_t sz_mtpf  = cfg.enable_mtp ? al256(static_cast<size_t>(6) * R * H * sizeof(uint16_t)) : 0;
    const size_t sz_mtpkv = cfg.enable_mtp ? al256(static_cast<size_t>(R) * 2 * KV_DIM * sizeof(uint16_t)) : 0;
    const size_t C_head   = sz_mtpf + sz_mtpkv;
    const size_t sz_emb   = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));

    const size_t sz_emb_1row    = al256(static_cast<size_t>(H) * sizeof(uint16_t));
    const size_t sz_mtp_resid   = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t));
    const size_t sz_mtp_x       = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t));
    const size_t sz_mtp_qkv     = al256(static_cast<size_t>(MTP_BLOCK) * (Q_DIM + 2 * KV_DIM) * sizeof(uint16_t));
    const size_t sz_mtp_q       = al256(static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t));
    const size_t sz_mtp_att     = al256(static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t));
    const size_t sz_mtp_y       = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(float));
    const size_t sz_mtp_gu      = al256(static_cast<size_t>(MTP_BLOCK) * 2 * MTP_INTER * sizeof(uint16_t));
    const size_t sz_mtp_act     = al256(static_cast<size_t>(MTP_BLOCK) * MTP_INTER * sizeof(uint16_t));
    constexpr size_t kMtpMaxSplits = 8;
    const size_t sz_mtp_po      = al256(kMtpMaxSplits * MTP_BLOCK * Q_HEADS * HEAD_DIM * sizeof(float));
    const size_t sz_mtp_pml     = al256(kMtpMaxSplits * MTP_BLOCK * Q_HEADS * 2 * sizeof(float));
    const size_t sz_mtp_rnn_ctx = al256(7ull * 3 * MTP_RANK * sizeof(float));
    const size_t sz_mtp_rnn_st  = al256(static_cast<size_t>(MTP_RANK) * sizeof(uint16_t));
    const size_t sz_mtp_latent  = al256(static_cast<size_t>(MTP_RANK) * sizeof(uint16_t));
    const size_t sz_mtp_base    = al256(static_cast<size_t>(MTP_BLOCK) * UNPADDED_VOCAB * sizeof(uint16_t));
    const size_t D_total = cfg.enable_mtp
        ? (sz_emb_1row + sz_mtp_resid + sz_mtp_x + sz_mtp_qkv + sz_mtp_q + sz_mtp_att + sz_mtp_y +
           sz_mtp_gu + sz_mtp_act + sz_mtp_po + sz_mtp_pml + sz_mtp_rnn_ctx + sz_mtp_rnn_st +
           sz_mtp_latent + sz_mtp_base)
        : 0;

    const size_t deq_off = std::max(A_base, C_head);
    const size_t A_total = std::max(A_keep + sz_r1_guard + A_sub_attn, deq_off + sz_deq);
    return std::max(std::max(A_total, B_total), std::max(sz_emb, D_total));
}

void InklingEngine::alloc_shared_arena(int ring_cap) {
    if (d_shared_arena) {
        INKD_CUDA_CHECK(cudaFree(d_shared_arena));
        d_shared_arena = nullptr;
        shared_arena_bytes = 0;
    }
    auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    const int R = cfg.max_batch_rows;
    const int P = R * kTopK;
    const size_t arena_bytes = compute_shared_arena_bytes(ring_cap, dsa_m_tile, max_attn_chunks);

    const size_t max_sub = static_cast<size_t>((ring_cap + 1023) / 1024);
    const size_t max_fld = static_cast<size_t>((ring_cap + 16383) / 16384);
    const bool use_custom_global_attn = dsa_enabled || cfg.kv_fp8;
    const size_t part_slots = use_custom_global_attn
        ? std::max<size_t>(static_cast<size_t>(16) * Q_HEADS * 8,
                           static_cast<size_t>(dsa_m_tile) * Q_HEADS)
        : std::max<size_t>(static_cast<size_t>(16) * Q_HEADS * std::max<size_t>(6, max_sub),
                           static_cast<size_t>(R) * Q_HEADS * max_fld);

    const size_t sz_arout   = al256(static_cast<size_t>(3) * R * H * sizeof(uint16_t));
    const size_t sz_gate    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_qprep   = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_relprep = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attout  = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_sink    = al256(static_cast<size_t>(R) * Q_HEADS * sizeof(uint16_t));
    const size_t A_keep     = sz_arout + sz_gate + sz_qprep + sz_relprep + sz_attout + sz_sink;

    const size_t sz_qkvrg   = al256(static_cast<size_t>(R) * 15104 * sizeof(uint16_t));
    const size_t sz_qraw    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_kraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_kconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_relraw  = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attdns  = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));
    const size_t sz_kdyn    = al256(static_cast<size_t>(R) * 32 * sizeof(float));
    const size_t sz_vdyn    = al256(static_cast<size_t>(R) * 32 * sizeof(float));
    const size_t A_pre      = sz_qkvrg + sz_qraw + sz_kraw + sz_vraw + sz_kconv + sz_vconv + sz_relraw + sz_attdns + sz_kdyn + sz_vdyn;
    const size_t A_base     = A_keep + A_pre;

    const size_t sz_r1_guard = 32768ull;
    rel_tab_max_rows = cfg.kv_fp8 ? std::max(16, num_slots) : R;
    const size_t sz_reltab  = al256(static_cast<size_t>(rel_tab_max_rows) * Q_HEADS * REL_EXTENT * sizeof(uint16_t));
    const size_t sz_parto   = al256(part_slots * HEAD_DIM * sizeof(float));
    const size_t sz_partml  = al256(part_slots * sizeof(float2));
    const size_t sz_dsa_iq  = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * kDsaR * sizeof(__nv_fp8_e4m3)) : 0;
    const size_t sz_dsa_iqs = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * sizeof(float)) : 0;
    const size_t sz_dsa_sc  = dsa_enabled ? al256(static_cast<size_t>(dsa_m_tile) * KV_HEADS * ring_cap * sizeof(uint16_t)) : 0;
    const size_t sz_dsa_tk  = dsa_enabled ? al256(static_cast<size_t>(dsa_m_tile) * KV_HEADS * cfg.dsa_topk * sizeof(int)) : 0;
    const size_t A_sub_attn = sz_reltab + sz_parto + sz_partml + sz_dsa_iq + sz_dsa_iqs + sz_dsa_sc + sz_dsa_tk;

    const bool need_deq = (cfg.dense_fmt != DenseFormat::BF16) || (cfg.enable_mtp && cfg.mtp_fmt != DenseFormat::BF16);
    const size_t sz_x_fp8    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(__nv_fp8_e4m3));
    const size_t sz_x_fp8_s  = al256(static_cast<size_t>(R) * sizeof(float));
    const size_t sz_x_mxfp8s = al256(ink_mxfp8_scale_bytes(R, Q_DIM));
    const size_t sz_fp8_lt   = sz_x_fp8 + sz_x_fp8_s + sz_x_mxfp8s;
    const size_t sz_deq = need_deq ? std::max(al256(static_cast<size_t>(15104) * H * sizeof(uint16_t)), sz_fp8_lt) : 0;

    const size_t sz_rtr   = al256(static_cast<size_t>(R) * kNumExperts * sizeof(float));
    const size_t sz_ex0   = std::max(sz_rtr, al256(static_cast<size_t>(P) * H * sizeof(half)));
    const size_t sz_ex1   = al256(static_cast<size_t>(P) * H * sizeof(half));
    const size_t sz_mlpn  = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));
    const size_t sz_exd   = std::max(sz_mlpn, al256(static_cast<size_t>(P) * kInter * sizeof(half)));
    const size_t sz_z_gu  = al256(static_cast<size_t>(2) * 4 * 16 * kTopK * kInter * sizeof(float));
    const size_t sz_z_dn  = al256(static_cast<size_t>(4) * 16 * kTopK * H * sizeof(float));
    const size_t sz_exy   = std::max(al256(static_cast<size_t>(256 * kTopK) * H * sizeof(float)), sz_z_gu + sz_z_dn);
    const size_t sz_mlpo  = al256(static_cast<size_t>(R) * H * sizeof(float));
    const size_t sz_mlpo_small_guard = al256(static_cast<size_t>(std::min(R, 256)) * H * sizeof(float));
    const size_t B_tail   = std::max(sz_mlpo, sz_mlpo_small_guard + sz_exy);
    const size_t B_total  = sz_ex0 + sz_ex1 + sz_exd + B_tail;

    const size_t sz_mtpf  = cfg.enable_mtp ? al256(static_cast<size_t>(6) * R * H * sizeof(uint16_t)) : 0;
    const size_t sz_mtpkv = cfg.enable_mtp ? al256(static_cast<size_t>(R) * 2 * KV_DIM * sizeof(uint16_t)) : 0;
    const size_t C_head   = sz_mtpf + sz_mtpkv;
    const size_t sz_emb   = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));

    const size_t sz_emb_1row    = al256(static_cast<size_t>(H) * sizeof(uint16_t));
    const size_t sz_mtp_resid   = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t));
    const size_t sz_mtp_x       = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t));
    const size_t sz_mtp_qkv     = al256(static_cast<size_t>(MTP_BLOCK) * (Q_DIM + 2 * KV_DIM) * sizeof(uint16_t));
    const size_t sz_mtp_q       = al256(static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t));
    const size_t sz_mtp_att     = al256(static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t));
    const size_t sz_mtp_y       = al256(static_cast<size_t>(MTP_BLOCK) * H * sizeof(float));
    const size_t sz_mtp_gu      = al256(static_cast<size_t>(MTP_BLOCK) * 2 * MTP_INTER * sizeof(uint16_t));
    const size_t sz_mtp_act     = al256(static_cast<size_t>(MTP_BLOCK) * MTP_INTER * sizeof(uint16_t));
    constexpr size_t kMtpMaxSplits = 8;
    const size_t sz_mtp_po      = al256(kMtpMaxSplits * MTP_BLOCK * Q_HEADS * HEAD_DIM * sizeof(float));
    const size_t sz_mtp_pml     = al256(kMtpMaxSplits * MTP_BLOCK * Q_HEADS * 2 * sizeof(float));
    const size_t sz_mtp_rnn_ctx = al256(7ull * 3 * MTP_RANK * sizeof(float));
    const size_t sz_mtp_rnn_st  = al256(static_cast<size_t>(MTP_RANK) * sizeof(uint16_t));
    const size_t sz_mtp_latent  = al256(static_cast<size_t>(MTP_RANK) * sizeof(uint16_t));
    const size_t sz_mtp_base    = al256(static_cast<size_t>(MTP_BLOCK) * UNPADDED_VOCAB * sizeof(uint16_t));
    const size_t D_total = cfg.enable_mtp
        ? (sz_emb_1row + sz_mtp_resid + sz_mtp_x + sz_mtp_qkv + sz_mtp_q + sz_mtp_att + sz_mtp_y +
           sz_mtp_gu + sz_mtp_act + sz_mtp_po + sz_mtp_pml + sz_mtp_rnn_ctx + sz_mtp_rnn_st +
           sz_mtp_latent + sz_mtp_base)
        : 0;

    const size_t deq_off = std::max(A_base, C_head);
    const size_t A_total = std::max(A_keep + sz_r1_guard + A_sub_attn, deq_off + sz_deq);
    const size_t unshared_bytes = sz_emb + A_base + A_sub_attn + sz_deq +
                                  (sz_rtr + sz_ex0 + sz_ex1 + sz_exd + sz_mlpn + sz_exy + sz_z_gu + sz_z_dn + sz_mlpo) +
                                  C_head + D_total;
    INKD_CUDA_CHECK(cudaMalloc(&d_shared_arena, arena_bytes));
    shared_arena_bytes = arena_bytes;
    arena_ring_cap = ring_cap;
    fprintf(stderr,
            "[inkd-arena] Shared scratch arena v4 (chunk=%d, ring=%d): %.1f MiB "
            "(A=%.1f MiB [rel_tab=%.1f MiB / %d rows, dsa_m_tile=%d], B=%.1f MiB, D=%.1f MiB; reclaimed %.1f MiB vs separate!)\n",
            R, ring_cap, arena_bytes / double(1ull << 20),
            A_total / double(1ull << 20), sz_reltab / double(1ull << 20), rel_tab_max_rows, dsa_m_tile,
            B_total / double(1ull << 20), D_total / double(1ull << 20), (unshared_bytes - arena_bytes) / double(1ull << 20));

    d_embed_gather = reinterpret_cast<uint16_t*>(d_shared_arena);

    // Overlay A (Attention 2a..2e)
    {
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* p = d_shared_arena + off; off += sz; return p; };
        d_ar_out     = static_cast<uint16_t*>(take(sz_arout));
        d_gate       = static_cast<uint16_t*>(take(sz_gate));
        d_q_prep     = static_cast<uint16_t*>(take(sz_qprep));
        d_rel_prep   = static_cast<uint16_t*>(take(sz_relprep));
        d_att_out    = static_cast<uint16_t*>(take(sz_attout));
        d_sink       = static_cast<uint16_t*>(take(sz_sink));
        d_qkvrg_out  = static_cast<uint16_t*>(take(sz_qkvrg));
        d_q_raw      = static_cast<uint16_t*>(take(sz_qraw));
        d_k_raw      = static_cast<uint16_t*>(take(sz_kraw));
        d_v_raw      = static_cast<uint16_t*>(take(sz_vraw));
        d_k_conv     = static_cast<uint16_t*>(take(sz_kconv));
        d_v_conv     = static_cast<uint16_t*>(take(sz_vconv));
        d_rel_raw    = static_cast<uint16_t*>(take(sz_relraw));
        d_attn_dense = static_cast<uint16_t*>(take(sz_attdns));
        d_k_dyn      = static_cast<float*>(take(sz_kdyn));
        d_v_dyn      = static_cast<float*>(take(sz_vdyn));
        size_t aoff  = A_keep + sz_r1_guard;
        d_rel_tab    = reinterpret_cast<uint16_t*>(d_shared_arena + aoff); aoff += sz_reltab;
        d_part_o     = reinterpret_cast<float*>(d_shared_arena + aoff);    aoff += sz_parto;
        d_part_ml    = reinterpret_cast<float2*>(d_shared_arena + aoff);   aoff += sz_partml;
        d_dsa_idx_q  = dsa_enabled ? reinterpret_cast<__nv_fp8_e4m3*>(d_shared_arena + aoff) : nullptr; aoff += sz_dsa_iq;
        d_dsa_idx_qs = dsa_enabled ? reinterpret_cast<float*>(d_shared_arena + aoff) : nullptr;         aoff += sz_dsa_iqs;
        const size_t score_off = aoff;
        d_dsa_scores = dsa_enabled ? reinterpret_cast<uint16_t*>(d_shared_arena + aoff) : nullptr;      aoff += sz_dsa_sc;
        const size_t topk_off = aoff;
        d_dsa_topk   = dsa_enabled ? reinterpret_cast<int*>(d_shared_arena + aoff) : nullptr;
        // 0-VRAM Flash-ShadowKV Slab-Streamed Prefill super-tile buffers inside existing Arena headroom!
        dsa_slab_super_rows = 0;
        dsa_part_cap_rows = static_cast<int>(part_slots / Q_HEADS);
        dsa_topk_cap_rows = dsa_m_tile;
        d_slab_part_o = nullptr;
        d_slab_part_ml = nullptr;
        if (dsa_enabled && d_dsa_scores && d_dsa_topk && arena_bytes > topk_off) {
            const size_t topk_avail = arena_bytes - topk_off;
            const size_t part_avail = sz_dsa_sc;
            const size_t topk_row_b = static_cast<size_t>(KV_HEADS) * cfg.dsa_topk * sizeof(int);
            const size_t part_row_b = static_cast<size_t>(Q_HEADS) * (HEAD_DIM * sizeof(float) + sizeof(float2));
            const int max_by_tk = (topk_row_b > 0) ? static_cast<int>(topk_avail / topk_row_b) : 0;
            dsa_topk_cap_rows = std::max(dsa_m_tile, max_by_tk);
            const int max_by_po = (part_row_b > 0) ? static_cast<int>(part_avail / part_row_b) : 0;
            int srows = std::min(R, std::min(max_by_tk, max_by_po));
            if (srows >= dsa_m_tile) {
                srows = (srows / dsa_m_tile) * dsa_m_tile;
                const size_t sz_spo = al256(static_cast<size_t>(srows) * Q_HEADS * HEAD_DIM * sizeof(float));
                const size_t sz_spm = al256(static_cast<size_t>(srows) * Q_HEADS * sizeof(float2));
                if (sz_spo + sz_spm <= part_avail) {
                    dsa_slab_super_rows = srows;
                    d_slab_part_o = reinterpret_cast<float*>(d_shared_arena + score_off);
                    d_slab_part_ml = reinterpret_cast<float2*>(d_shared_arena + score_off + sz_spo);
                }
            }
        }
        d_dequant_tmp = need_deq ? reinterpret_cast<uint16_t*>(d_shared_arena + deq_off) : nullptr;
        d_x_fp8       = need_deq ? reinterpret_cast<__nv_fp8_e4m3*>(d_shared_arena + deq_off) : nullptr;
        d_x_fp8_s     = need_deq ? reinterpret_cast<float*>(d_shared_arena + deq_off + sz_x_fp8) : nullptr;
        d_x_mxfp8_s   = need_deq ? reinterpret_cast<uint8_t*>(d_shared_arena + deq_off + sz_x_fp8 + sz_x_fp8_s) : nullptr;
        d_lt_ws       = d_cublas_ws;
    }
    // Overlay B (MoE 2f..2h; starts at 0)
    const bool keep_mlpn_sep = shared_experts.active || !cfg.shared_experts_path.empty() || cfg.keep_mlp_normed_separate;
    if (d_mlp_normed_sep) {
        INKD_CUDA_CHECK(cudaFree(d_mlp_normed_sep));
        d_mlp_normed_sep = nullptr;
    }
    if (keep_mlpn_sep) {
        INKD_CUDA_CHECK(cudaMalloc(&d_mlp_normed_sep, sz_mlpn));
    }
    {
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* p = d_shared_arena + off; off += sz; return p; };
        d_ex_x0         = static_cast<half*>(take(sz_ex0));
        d_router_scores = reinterpret_cast<float*>(d_ex_x0);
        d_ex_x1         = static_cast<half*>(take(sz_ex1));
        d_ex_xd         = static_cast<half*>(take(sz_exd));
        d_mlp_normed    = keep_mlpn_sep ? d_mlp_normed_sep : reinterpret_cast<uint16_t*>(d_ex_xd);
        d_mlp_out_f32   = reinterpret_cast<float*>(d_shared_arena + off);
        d_ex_y          = reinterpret_cast<float*>(d_shared_arena + off + sz_mlpo_small_guard);
        d_ex_z          = d_ex_y;
        d_ex_z_down     = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_ex_y) + sz_z_gu);
    }
    // Overlay C & D (MTP absorb + draft transient scratch inside shared arena)
    if (cfg.enable_mtp) {
        d_mtp_fused  = reinterpret_cast<uint16_t*>(d_shared_arena);
        d_mtp_ctx_kv = reinterpret_cast<uint16_t*>(d_shared_arena + sz_mtpf);
        size_t doff = sz_emb_1row;
        auto dtake = [&](size_t sz) -> void* { void* p = d_shared_arena + doff; doff += sz; return p; };
        d_mtp_resid     = static_cast<uint16_t*>(dtake(sz_mtp_resid));
        d_mtp_x         = static_cast<uint16_t*>(dtake(sz_mtp_x));
        d_mtp_qkv       = static_cast<uint16_t*>(dtake(sz_mtp_qkv));
        d_mtp_q         = static_cast<uint16_t*>(dtake(sz_mtp_q));
        d_mtp_att       = static_cast<uint16_t*>(dtake(sz_mtp_att));
        d_mtp_y         = static_cast<float*>(dtake(sz_mtp_y));
        d_mtp_gu        = static_cast<uint16_t*>(dtake(sz_mtp_gu));
        d_mtp_act       = static_cast<uint16_t*>(dtake(sz_mtp_act));
        d_mtp_po        = static_cast<float*>(dtake(sz_mtp_po));
        d_mtp_pml       = static_cast<float*>(dtake(sz_mtp_pml));
        d_mtp_rnn_ctx   = static_cast<float*>(dtake(sz_mtp_rnn_ctx));
        d_mtp_rnn_state = static_cast<uint16_t*>(dtake(sz_mtp_rnn_st));
        d_mtp_latent    = static_cast<uint16_t*>(dtake(sz_mtp_latent));
        d_mtp_base      = static_cast<uint16_t*>(dtake(sz_mtp_base));
    }
}

void InklingEngine::free_global_kv_buffers() {
    for (int g = 0; g < 8; ++g) {
        const int l = g * 6 + 5;
        if (d_kc[l]) { cudaFree(d_kc[l]); d_kc[l] = nullptr; }
        if (d_vc[l]) { cudaFree(d_vc[l]); d_vc[l] = nullptr; }
        if (d_kc_fp8[g]) { cudaFree(d_kc_fp8[g]); d_kc_fp8[g] = nullptr; }
        if (d_kc_sf[g]) { cudaFree(d_kc_sf[g]); d_kc_sf[g] = nullptr; }
        if (d_vc_fp8[g]) { cudaFree(d_vc_fp8[g]); d_vc_fp8[g] = nullptr; }
        if (d_vc_sf[g]) { cudaFree(d_vc_sf[g]); d_vc_sf[g] = nullptr; }
        if (d_dsa_idx_k[g]) { cudaFree(d_dsa_idx_k[g]); d_dsa_idx_k[g] = nullptr; }
        if (d_dsa_idx_ks[g]) { cudaFree(d_dsa_idx_ks[g]); d_dsa_idx_ks[g] = nullptr; }
        if (d_dsa_ksum[g]) { cudaFree(d_dsa_ksum[g]); d_dsa_ksum[g] = nullptr; }
        if (d_dsa_vsum[g]) { cudaFree(d_dsa_vsum[g]); d_dsa_vsum[g] = nullptr; }
    }
    if (d_mtp_kc[2]) { cudaFree(d_mtp_kc[2]); d_mtp_kc[2] = nullptr; }
    if (d_mtp_vc[2]) { cudaFree(d_mtp_vc[2]); d_mtp_vc[2] = nullptr; }
    shadow_kv.free_all();
    global_kv_bytes = 0;
}

void InklingEngine::alloc_global_kv_buffers(int ring_cap) {
    global_ring = ((ring_cap + 63) / 64) * 64;
    glob_slot_elems = static_cast<size_t>(KV_HEADS) * global_ring * HEAD_DIM;
    glob_slot_sf_elems = static_cast<size_t>(KV_HEADS) * global_ring;
    dsa_idx_k_slot_elems = static_cast<size_t>(KV_HEADS) * global_ring * kDsaR;
    dsa_max_blks = (global_ring / kDsaPrefixBlk) + 2;
    dsa_slot_sum_elems = static_cast<size_t>(KV_HEADS) * dsa_max_blks * HEAD_DIM;

    for (int g = 0; g < 8; ++g) {
        const int l = g * 6 + 5;
        if (!shadow_kv_active) {
            if (cfg.kv_fp8) {
                const size_t nb_fp8 = static_cast<size_t>(num_slots) * glob_slot_elems * sizeof(__nv_fp8_e4m3);
                const size_t nb_sf  = static_cast<size_t>(num_slots) * glob_slot_sf_elems * sizeof(half);
                INKD_CUDA_CHECK(cudaMalloc(&d_kc_fp8[g], nb_fp8));
                INKD_CUDA_CHECK(cudaMalloc(&d_kc_sf[g], nb_sf));
                INKD_CUDA_CHECK(cudaMalloc(&d_vc_fp8[g], nb_fp8));
                INKD_CUDA_CHECK(cudaMalloc(&d_vc_sf[g], nb_sf));
            } else {
                const size_t nb = static_cast<size_t>(num_slots) * glob_slot_elems * sizeof(uint16_t);
                INKD_CUDA_CHECK(cudaMalloc(&d_kc[l], nb));
                INKD_CUDA_CHECK(cudaMalloc(&d_vc[l], nb));
            }
        }
        if (dsa_enabled) {
            const size_t nb_ik = static_cast<size_t>(num_slots) * dsa_idx_k_slot_elems * sizeof(__nv_fp8_e4m3);
            const size_t nb_is = static_cast<size_t>(num_slots) * glob_slot_sf_elems * sizeof(half);
            const size_t nb_ps = static_cast<size_t>(num_slots) * dsa_slot_sum_elems * sizeof(float);
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_idx_k[g], nb_ik));
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_idx_ks[g], nb_is));
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_ksum[g], nb_ps));
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_vsum[g], nb_ps));
        }
    }
    if (shadow_kv_active) {
        shadow_kv.init(global_ring, cfg.shadow_kv_cache_tokens);
        shadow_kv.admit_mode = cfg.shadow_kv_admit_mode;
        shadow_kv.max_promote_per_head = cfg.shadow_kv_max_promote;
    }
    if (cfg.enable_mtp) {
        const int mtp_l2_ring = shadow_kv_active ? (kMtpShadowGlobalWin + MTP_BLOCK) : (global_ring + MTP_BLOCK);
        const size_t nb = static_cast<size_t>(mtp_l2_ring) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_kc[2], nb));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_vc[2], nb));
    }
    global_kv_bytes = estimate_global_kv_bytes(global_ring);
}

void InklingEngine::ensure_kv_capacity(int needed_pos) {
    if (needed_pos <= global_ring) return;  // 0 ns fast path!
    static constexpr int kHardMaxContextCap = 1048576;  // 1M native architectural ceiling
    const int max_lim = (max_context_limit > 0) ? max_context_limit : ((cfg.max_context + 63) / 64) * 64;
    if (needed_pos > kHardMaxContextCap) {
        throw std::runtime_error("prompt exceeds hard architectural max_context (" + std::to_string(needed_pos) +
                                 " > " + std::to_string(kHardMaxContextCap) + ")");
    }
    if (needed_pos > max_lim) {
        int new_lim = std::max(65536, max_lim);
        while (new_lim < needed_pos && new_lim < kHardMaxContextCap) {
            if (new_lim >= kHardMaxContextCap / 2) {
                new_lim = kHardMaxContextCap;
                break;
            }
            new_lim *= 2;
        }
        new_lim = std::min(kHardMaxContextCap, ((new_lim + 63) / 64) * 64);
        fprintf(stderr,
                "[inkd-kv] [NOTIFY][DYNAMIC_CONTEXT_EXPAND] needed_pos=%d exceeded max_context_limit=%d -> dynamically expanding max_context_limit to %d (evicting cold VRAM experts to PinnedRAM as needed)\n",
                needed_pos, max_lim, new_lim);
        fflush(stderr);
        max_context_limit = new_lim;
        cfg.max_context = new_lim;
    }
    const int old_ring = global_ring;
    const int new_ring = next_kv_tier(needed_pos);
    if (new_ring <= old_ring) return;

    auto t0 = std::chrono::steady_clock::now();
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    clear_graph_caches();

    const size_t old_glob_slot_elems = glob_slot_elems;
    const size_t old_glob_slot_sf_elems = glob_slot_sf_elems;
    const size_t old_dsa_idx_k_slot_elems = dsa_idx_k_slot_elems;
    const int old_dsa_max_blks = dsa_max_blks;
    const size_t old_dsa_slot_sum_elems = dsa_slot_sum_elems;

    const size_t new_glob_slot_elems = static_cast<size_t>(KV_HEADS) * new_ring * HEAD_DIM;
    const size_t new_glob_slot_sf_elems = static_cast<size_t>(KV_HEADS) * new_ring;
    const size_t new_dsa_idx_k_slot_elems = static_cast<size_t>(KV_HEADS) * new_ring * kDsaR;
    const int new_dsa_max_blks = (new_ring / kDsaPrefixBlk) + 2;
    const size_t new_dsa_slot_sum_elems = static_cast<size_t>(KV_HEADS) * new_dsa_max_blks * HEAD_DIM;

    int new_dsa_m_tile = dsa_m_tile;
    size_t new_max_attn_chunks = max_attn_chunks;
    const int eff_arena_ring = std::max(new_ring, elastic_b1.enabled ? elastic_b1.max_allocated_ring() : 0);
    const size_t new_arena_bytes = d_shared_arena
        ? compute_shared_arena_bytes(eff_arena_ring, new_dsa_m_tile, new_max_attn_chunks)
        : 0ull;
    const bool need_arena_realloc = (d_shared_arena != nullptr) &&
        (new_arena_bytes != shared_arena_bytes || new_dsa_m_tile != dsa_m_tile ||
         new_max_attn_chunks != max_attn_chunks || eff_arena_ring > arena_ring_cap);

    enum class KvBufKind {
        MTP_K, MTP_V,
        GLOB_FP8_K, GLOB_FP8_V, GLOB_SF_K, GLOB_SF_V,
        GLOB_BF16_K, GLOB_BF16_V,
        DSA_IDX_K, DSA_IDX_KS, DSA_KSUM, DSA_VSUM
    };
    struct ResizeOp {
        KvBufKind kind;
        int idx;
        size_t old_bytes;
        size_t new_bytes;
    };
    std::vector<ResizeOp> ops;
    ops.reserve(84);
    if (cfg.enable_mtp && !shadow_kv_active && d_mtp_kc[2] && d_mtp_vc[2]) {
        const size_t ob = static_cast<size_t>(old_ring + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t nb = static_cast<size_t>(new_ring + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        ops.push_back({KvBufKind::MTP_K, 2, ob, nb});
        ops.push_back({KvBufKind::MTP_V, 2, ob, nb});
    }
    for (int g = 0; g < 8; ++g) {
        const int l = g * 6 + 5;
        if (cfg.kv_fp8) {
            if (d_kc_fp8[g]) {
                const size_t ob = static_cast<size_t>(num_slots) * old_glob_slot_elems * sizeof(__nv_fp8_e4m3);
                const size_t nb = static_cast<size_t>(num_slots) * new_glob_slot_elems * sizeof(__nv_fp8_e4m3);
                ops.push_back({KvBufKind::GLOB_FP8_K, g, ob, nb});
                ops.push_back({KvBufKind::GLOB_FP8_V, g, ob, nb});
            }
            if (d_kc_sf[g]) {
                const size_t ob = static_cast<size_t>(num_slots) * old_glob_slot_sf_elems * sizeof(half);
                const size_t nb = static_cast<size_t>(num_slots) * new_glob_slot_sf_elems * sizeof(half);
                ops.push_back({KvBufKind::GLOB_SF_K, g, ob, nb});
                ops.push_back({KvBufKind::GLOB_SF_V, g, ob, nb});
            }
        } else if (d_kc[l]) {
            const size_t ob = static_cast<size_t>(num_slots) * old_glob_slot_elems * sizeof(uint16_t);
            const size_t nb = static_cast<size_t>(num_slots) * new_glob_slot_elems * sizeof(uint16_t);
            ops.push_back({KvBufKind::GLOB_BF16_K, l, ob, nb});
            ops.push_back({KvBufKind::GLOB_BF16_V, l, ob, nb});
        }
        if (dsa_enabled && d_dsa_idx_k[g]) {
            const size_t ob_ik = static_cast<size_t>(num_slots) * old_dsa_idx_k_slot_elems * sizeof(__nv_fp8_e4m3);
            const size_t nb_ik = static_cast<size_t>(num_slots) * new_dsa_idx_k_slot_elems * sizeof(__nv_fp8_e4m3);
            ops.push_back({KvBufKind::DSA_IDX_K, g, ob_ik, nb_ik});
            const size_t ob_is = static_cast<size_t>(num_slots) * old_glob_slot_sf_elems * sizeof(half);
            const size_t nb_is = static_cast<size_t>(num_slots) * new_glob_slot_sf_elems * sizeof(half);
            ops.push_back({KvBufKind::DSA_IDX_KS, g, ob_is, nb_is});
            const size_t ob_ps = static_cast<size_t>(num_slots) * old_dsa_slot_sum_elems * sizeof(float);
            const size_t nb_ps = static_cast<size_t>(num_slots) * new_dsa_slot_sum_elems * sizeof(float);
            ops.push_back({KvBufKind::DSA_KSUM, g, ob_ps, nb_ps});
            ops.push_back({KvBufKind::DSA_VSUM, g, ob_ps, nb_ps});
        }
    }
    // Sort descending by new_bytes: largest tensors resize first so worst-case transient overlap is only ~few MiB!
    std::stable_sort(ops.begin(), ops.end(), [](const ResizeOp& a, const ResizeOp& b) {
        return a.new_bytes > b.new_bytes;
    });

    int64_t net = need_arena_realloc ? -static_cast<int64_t>(shared_arena_bytes) : 0ll;
    int64_t peak_extra = 0;
    for (const auto& op : ops) {
        net += static_cast<int64_t>(op.new_bytes);
        if (net > peak_extra) peak_extra = net;
        net -= static_cast<int64_t>(op.old_bytes);
    }
    if (need_arena_realloc) {
        net += static_cast<int64_t>(new_arena_bytes);
        if (net > peak_extra) peak_extra = net;
    }
    if (shadow_kv_active && shadow_kv.initialized) {
        const size_t old_sv = ShadowKvManager::estimate_vram_bytes(old_ring, cfg.shadow_kv_cache_tokens);
        const size_t new_sv = ShadowKvManager::estimate_vram_bytes(new_ring, cfg.shadow_kv_cache_tokens);
        if (new_sv > old_sv) {
            net += static_cast<int64_t>(new_sv - old_sv);
            if (net > peak_extra) peak_extra = net;
        }
    }
    const size_t needed_vram = (peak_extra > 0) ? static_cast<size_t>(peak_extra) : 0ull;
    const size_t headroom_b = (expert_store.safety_headroom_bytes > 0)
        ? expert_store.safety_headroom_bytes
        : static_cast<size_t>(std::max(0.0, cfg.vram_headroom_gib) * (1024.0 * 1024.0 * 1024.0));
    const size_t target_free = needed_vram + headroom_b + (64ull << 20);
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t evicted_b = 0;
    if (free_b < target_free) {
        evicted_b = expert_store.evict_vram_bytes(target_free - free_b);
    }

    if (need_arena_realloc && d_shared_arena) {
        INKD_CUDA_CHECK(cudaFree(d_shared_arena));
        d_shared_arena = nullptr;
        shared_arena_bytes = 0;
    }

    auto alloc_with_evict = [&](void** dst, size_t nbytes) {
        cudaError_t err = cudaMalloc(dst, nbytes);
        if (err == cudaSuccess) return;
        (void)cudaGetLastError();
        const size_t got = expert_store.evict_vram_bytes(nbytes + (64ull << 20));
        evicted_b += got;
        if (got > 0) {
            err = cudaMalloc(dst, nbytes);
            if (err == cudaSuccess) return;
        }
        throw std::runtime_error(std::string("CUDA OOM in ensure_kv_capacity allocating ") +
                                 std::to_string(nbytes) + " bytes: " + cudaGetErrorString(err));
    };

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);

    auto grow_2d_slot_buf = [&](auto*& ptr, size_t elem_width, size_t old_slot_el, size_t new_slot_el) {
        using ElemT = typename std::remove_pointer<typename std::remove_reference<decltype(ptr)>::type>::type;
        ElemT* np = nullptr;
        alloc_with_evict(reinterpret_cast<void**>(&np), static_cast<size_t>(num_slots) * new_slot_el * sizeof(ElemT));
        const size_t spitch = static_cast<size_t>(old_ring) * elem_width * sizeof(ElemT);
        const size_t dpitch = static_cast<size_t>(new_ring) * elem_width * sizeof(ElemT);
        for (int s = 0; s < num_slots; ++s) {
            const int P = std::min(slot_pos[s], old_ring);
            if (P <= 0) continue;
            const size_t copy_w = static_cast<size_t>(P) * elem_width * sizeof(ElemT);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                np + static_cast<size_t>(s) * new_slot_el, dpitch,
                ptr + static_cast<size_t>(s) * old_slot_el, spitch,
                copy_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
        }
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        INKD_CUDA_CHECK(cudaFree(ptr));
        ptr = np;
    };

    auto grow_dsa_sum_buf = [&](float*& ptr, int g) {
        float* np = nullptr;
        alloc_with_evict(reinterpret_cast<void**>(&np), static_cast<size_t>(num_slots) * new_dsa_slot_sum_elems * sizeof(float));
        const size_t spitch = static_cast<size_t>(old_dsa_max_blks) * HEAD_DIM * sizeof(float);
        const size_t dpitch = static_cast<size_t>(new_dsa_max_blks) * HEAD_DIM * sizeof(float);
        for (int s = 0; s < num_slots; ++s) {
            const int blks = slot_dsa_blks_done[s][g];
            if (blks <= 0) continue;
            const size_t copy_w = static_cast<size_t>(blks + 1) * HEAD_DIM * sizeof(float);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                np + static_cast<size_t>(s) * new_dsa_slot_sum_elems, dpitch,
                ptr + static_cast<size_t>(s) * old_dsa_slot_sum_elems, spitch,
                copy_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
        }
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        INKD_CUDA_CHECK(cudaFree(ptr));
        ptr = np;
    };

    auto grow_mtp_buf = [&](uint16_t*& ptr) {
        uint16_t* np = nullptr;
        const size_t nb = static_cast<size_t>(new_ring + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        alloc_with_evict(reinterpret_cast<void**>(&np), nb);
        const int copy_n = std::min(mtp_pos, old_ring);
        if (copy_n > 0) {
            const size_t cb = static_cast<size_t>(copy_n) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMemcpyAsync(np, ptr, cb, cudaMemcpyDeviceToDevice, st));
        }
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        INKD_CUDA_CHECK(cudaFree(ptr));
        ptr = np;
    };

    for (const auto& op : ops) {
        switch (op.kind) {
            case KvBufKind::MTP_K:       grow_mtp_buf(d_mtp_kc[2]); break;
            case KvBufKind::MTP_V:       grow_mtp_buf(d_mtp_vc[2]); break;
            case KvBufKind::GLOB_FP8_K:  grow_2d_slot_buf(d_kc_fp8[op.idx], HEAD_DIM, old_glob_slot_elems, new_glob_slot_elems); break;
            case KvBufKind::GLOB_FP8_V:  grow_2d_slot_buf(d_vc_fp8[op.idx], HEAD_DIM, old_glob_slot_elems, new_glob_slot_elems); break;
            case KvBufKind::GLOB_SF_K:   grow_2d_slot_buf(d_kc_sf[op.idx], 1, old_glob_slot_sf_elems, new_glob_slot_sf_elems); break;
            case KvBufKind::GLOB_SF_V:   grow_2d_slot_buf(d_vc_sf[op.idx], 1, old_glob_slot_sf_elems, new_glob_slot_sf_elems); break;
            case KvBufKind::GLOB_BF16_K: grow_2d_slot_buf(d_kc[op.idx], HEAD_DIM, old_glob_slot_elems, new_glob_slot_elems); break;
            case KvBufKind::GLOB_BF16_V: grow_2d_slot_buf(d_vc[op.idx], HEAD_DIM, old_glob_slot_elems, new_glob_slot_elems); break;
            case KvBufKind::DSA_IDX_K:   grow_2d_slot_buf(d_dsa_idx_k[op.idx], kDsaR, old_dsa_idx_k_slot_elems, new_dsa_idx_k_slot_elems); break;
            case KvBufKind::DSA_IDX_KS:  grow_2d_slot_buf(d_dsa_idx_ks[op.idx], 1, old_glob_slot_sf_elems, new_glob_slot_sf_elems); break;
            case KvBufKind::DSA_KSUM:    grow_dsa_sum_buf(d_dsa_ksum[op.idx], op.idx); break;
            case KvBufKind::DSA_VSUM:    grow_dsa_sum_buf(d_dsa_vsum[op.idx], op.idx); break;
        }
    }

    if (shadow_kv_active && shadow_kv.initialized) {
        shadow_kv.grow_max_pages(new_ring, st);
    }

    global_ring = new_ring;
    glob_slot_elems = new_glob_slot_elems;
    glob_slot_sf_elems = new_glob_slot_sf_elems;
    dsa_idx_k_slot_elems = new_dsa_idx_k_slot_elems;
    dsa_max_blks = new_dsa_max_blks;
    dsa_slot_sum_elems = new_dsa_slot_sum_elems;
    global_kv_bytes = estimate_global_kv_bytes(new_ring);

    if (need_arena_realloc) {
        alloc_shared_arena(eff_arena_ring);
    }
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    stat_kv_grows++;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr,
            "[inkd-kv] Dynamic KV GROW %d -> %d (needed=%d, KV=%.2f GiB, evicted=%.2f GiB, free=%.2f GiB) in %.1fms\n",
            old_ring, new_ring, needed_pos, global_kv_bytes / double(1ull << 30),
            evicted_b / double(1ull << 30), free_b / double(1ull << 30), ms);
}

bool InklingEngine::maybe_shrink_kv_to_init() {
    if (kv_init_ring <= 0) return false;
    if (global_ring <= kv_init_ring) {
        if (shadow_kv_active && shadow_kv.initialized && shadow_kv.total_host_slab_bytes() > 0) {
            const size_t freed_ram = shadow_kv.total_host_slab_bytes();
            cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
            shadow_kv.reset(/*keep_tokens=*/0, st);
            clear_prompt_checkpoints();
            stat_kv_shrinks++;
            fprintf(stderr,
                    "[inkd-shadow-kv] Freed %.1f MiB lazy host RAM slabs on SHRINK_KV (ring=%d)\n",
                    freed_ram / double(1ull << 20), global_ring);
            return true;
        }
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    clear_graph_caches();

    const int old_ring = global_ring;
    const bool had_arena = (d_shared_arena != nullptr);
    free_global_kv_buffers();
    if (had_arena) {
        INKD_CUDA_CHECK(cudaFree(d_shared_arena));
        d_shared_arena = nullptr;
        shared_arena_bytes = 0;
    }

    alloc_global_kv_buffers(kv_init_ring);
    if (had_arena) {
        const int keep_arena_ring = std::max(kv_init_ring, elastic_b1.enabled ? elastic_b1.max_allocated_ring() : 0);
        alloc_shared_arena(keep_arena_ring);
    }
    reset_state();

    const size_t reclaimed_b = expert_store.reclaim_vram_bytes(~static_cast<size_t>(0));
    stat_kv_shrinks++;
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[inkd-kv] Dynamic KV SHRINK %d -> %d (KV=%.2f GiB, reclaimed=%.2f GiB experts -> %zu VRAM experts, free=%.2f GiB) in %.1fms\n",
            old_ring, global_ring, global_kv_bytes / double(1ull << 30),
            reclaimed_b / double(1ull << 30), expert_store.total_vram_experts,
            free_b / double(1ull << 30), ms);
    return true;
}

void InklingEngine::alloc_workspace() {
    num_slots = std::max(1, std::min(cfg.num_slots, kMaxSlotsCap));
    if (cfg.shadow_kv) {
        if (!cfg.kv_fp8 || !dsa_enabled || num_slots != 1) {
            throw std::runtime_error(
                "--shadow-kv 1 requires --kv-fp8 1, --dsa-weights <path>, and --num-slots 1 "
                "(got kv_fp8=" + std::to_string(cfg.kv_fp8 ? 1 : 0) +
                ", dsa_enabled=" + std::to_string(dsa_enabled ? 1 : 0) +
                ", num_slots=" + std::to_string(num_slots) + ")");
        }
        shadow_kv_active = true;
    } else {
        shadow_kv_active = false;
    }
    auto align64 = [](int n) -> int { return ((n + 63) / 64) * 64; };
    max_context_limit = align64(std::max(64, cfg.max_context));
    int init_ctx = cfg.kv_init_context;
    if (init_ctx <= 0) {
        if (num_slots == 1) {
            init_ctx = (max_context_limit > 131072) ? 131072 : max_context_limit;
        } else {
            // B4a: Dynamic multi-slot KV init ring (ONLY when num_slots > 1!): starts at 8192 to keep
            // ~3.5 GiB more hot EXL3 experts in VRAM and grows seamlessly 8K->16K->32K on demand!
            init_ctx = (max_context_limit > 8192) ? 8192 : max_context_limit;
        }
    }
    kv_init_ring = std::min(max_context_limit, align64(std::max(64, init_ctx)));
    global_ring = kv_init_ring;
    const int R = cfg.max_batch_rows;
    const int P = R * kTopK;

    swa_slot_elems = static_cast<size_t>(KV_HEADS) * SWA_RING * HEAD_DIM;
    const bool want_b5_large_swa = !cfg.loop_b5_disabled &&
                                   (num_slots == 1) &&
                                   (R > SWA_WIN) &&
                                   (cfg.loop_b5 || adapter_has_loop_b5(cfg.adapter_path));
    const int b5_swa_ring = want_b5_large_swa
        ? std::max(SWA_RING, ((R + SWA_WIN + 1023) / 1024) * 1024)
        : SWA_RING;
    for (int l = 0; l < kNumLayers; ++l) {
        if (!dense[l].is_global) {
            const bool is_b5_swa = (l >= LoopB5State::kLStart && l <= LoopB5State::kLEnd);
            layer_swa_ring[l] = is_b5_swa ? b5_swa_ring : SWA_RING;
        } else {
            layer_swa_ring[l] = 0;
        }
    }

    // KV caches & contiguous conv states; gate rewind backup/hist buffers strictly on cfg.enable_mtp or multi-slot/elastic batch_suffix_draft!
    // ZERO extra VRAM or RAM when num_slots == 1 and elastic_bank1_max_slots == 0!
    const bool enable_batch_spec = (num_slots > 1 || cfg.elastic_bank1_max_slots > 0) && cfg.batch_suffix_draft;
    conv_hist_cap_rows = enable_batch_spec ? std::max(MTP_BLOCK, kBatchSpecMaxRows) : MTP_BLOCK;
    size_t swa_kv_bytes = 0;
    const size_t per_layer_conv_floats = 3ull * (KV_DIM + KV_DIM + H + H);
    const size_t per_layer_hist_floats = static_cast<size_t>(conv_hist_cap_rows) * (KV_DIM + KV_DIM + H + H);
    conv_slot_bytes = static_cast<size_t>(kNumLayers) * per_layer_conv_floats * sizeof(float);
    conv_state_bytes = static_cast<size_t>(num_slots) * conv_slot_bytes;
    const size_t conv_hist_bytes = static_cast<size_t>(kNumLayers) * per_layer_hist_floats * sizeof(float);
    INKD_CUDA_CHECK(cudaMalloc(&d_conv_state_buf, conv_state_bytes));
    if (cfg.enable_mtp || enable_batch_spec) {
        INKD_CUDA_CHECK(cudaMalloc(&d_conv_bak_buf, conv_state_bytes));
        INKD_CUDA_CHECK(cudaMalloc(&d_conv_hist_buf, conv_hist_bytes));
    } else {
        d_conv_bak_buf = nullptr;
        d_conv_hist_buf = nullptr;
    }

    std::vector<InkRewindSite> h_sites;
    h_sites.reserve(kNumLayers * 4);
    size_t state_off_f = 0;
    size_t hist_off_f = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (!dense[l].is_global) {
            size_t nb = static_cast<size_t>(num_slots) * layer_swa_slot_elems(l) * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&d_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&d_vc[l], nb));
            swa_kv_bytes += 2 * nb;
        }

        auto reg_site = [&](float*& st_ptr, float*& hist_ptr, int C) {
            st_ptr = d_conv_state_buf + state_off_f;
            hist_ptr = d_conv_hist_buf ? (d_conv_hist_buf + hist_off_f) : nullptr;
            InkRewindSite rs{};
            rs.state = st_ptr;
            rs.backup = static_cast<long long>(state_off_f * sizeof(float));
            rs.hist = static_cast<long long>(hist_off_f * sizeof(float));
            rs.C = C;
            rs.pad = 0;
            h_sites.push_back(rs);
            state_off_f += static_cast<size_t>(num_slots) * 3ull * C;
            hist_off_f += static_cast<size_t>(conv_hist_cap_rows) * C;
        };
        reg_site(d_conv_k[l], d_conv_k_hist[l], KV_DIM);
        reg_site(d_conv_v[l], d_conv_v_hist[l], KV_DIM);
        reg_site(d_conv_a[l], d_conv_a_hist[l], H);
        reg_site(d_conv_m[l], d_conv_m_hist[l], H);
    }
    INKD_CUDA_CHECK(cudaMalloc(&d_rewind_sites, h_sites.size() * sizeof(InkRewindSite)));
    INKD_CUDA_CHECK(cudaMemcpy(d_rewind_sites, h_sites.data(), h_sites.size() * sizeof(InkRewindSite), cudaMemcpyHostToDevice));

    // Allocate Global KV buffers (8 main global layers + DSA_idx + MTP global layer 2) at initial ring = kv_init_ring!
    alloc_global_kv_buffers(kv_init_ring);
    const size_t kv_bytes = swa_kv_bytes + global_kv_bytes;
    if (b5_swa_ring > SWA_RING) {
        fprintf(stderr,
                "[inkd-kv] Allocated %d slot(s) x [35 SWA (W=%d, ring=%d) + 5 B5-SWA L30..34 (W=%d, ring=%d) + 8 Global (init_ring=%d, max_context=%d, %s%s%s)] KV cache: %.2f GiB\n",
                num_slots, SWA_WIN, SWA_RING, SWA_WIN, b5_swa_ring, global_ring, max_context_limit,
                cfg.kv_fp8 ? "FP8" : "BF16", dsa_enabled ? "+DSA_idx" : "",
                shadow_kv_active ? ("+ShadowKV(hot=" + std::to_string(shadow_kv.cache_tokens) + ")").c_str() : "",
                kv_bytes / double(1ull << 30));
    } else {
        fprintf(stderr,
                "[inkd-kv] Allocated %d slot(s) x [40 SWA (W=%d, ring=%d) + 8 Global (init_ring=%d, max_context=%d, %s%s%s)] KV cache: %.2f GiB\n",
                num_slots, SWA_WIN, SWA_RING, global_ring, max_context_limit,
                cfg.kv_fp8 ? "FP8" : "BF16", dsa_enabled ? "+DSA_idx" : "",
                shadow_kv_active ? ("+ShadowKV(hot=" + std::to_string(shadow_kv.cache_tokens) + ")").c_str() : "",
                kv_bytes / double(1ull << 30));
    }

    INKD_CUDA_CHECK(cudaMalloc(&d_iota_ids, static_cast<size_t>(R) * sizeof(int)));
    std::vector<int> iota(R);
    for (int i = 0; i < R; ++i) iota[i] = i;
    INKD_CUDA_CHECK(cudaMemcpy(d_iota_ids, iota.data(), static_cast<size_t>(R) * sizeof(int), cudaMemcpyHostToDevice));

    INKD_CUDA_CHECK(cudaMalloc(&d_p, static_cast<size_t>(R) * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_blocks, static_cast<size_t>(8) * R * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_block_rrs, static_cast<size_t>(8) * R * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(R) * H * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_pick, static_cast<size_t>(P) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_wts, static_cast<size_t>(P) * sizeof(float)));
    if (cfg.enable_mtp) {
        mtp_tap_cap = std::min(R, 1024);
        INKD_CUDA_CHECK(cudaMalloc(&d_taps, static_cast<size_t>(mtp_tap_cap) * 8 * H * sizeof(uint16_t)));
        mtp_g2_cap = (R > mtp_tap_cap) ? std::max(0, std::min(R, kMtpShadowGlobalWin) - mtp_tap_cap) : 0;
        if (mtp_g2_cap > 0) {
            INKD_CUDA_CHECK(cudaMalloc(&d_taps_g2_f32, static_cast<size_t>(mtp_g2_cap) * H * sizeof(float)));
        } else {
            d_taps_g2_f32 = nullptr;
        }
    } else {
        mtp_tap_cap = 0;
        mtp_g2_cap = 0;
        d_taps = nullptr;
        d_taps_g2_f32 = nullptr;
    }
    INKD_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(MTP_BLOCK) * UNPADDED_VOCAB * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_top1_val, MTP_BLOCK * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_top1_id, MTP_BLOCK * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_val, 512 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_val2, 512 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_id, 512 * sizeof(int)));

    // Shared Scratch Arena v4 (zero-loss maximal temporal aliasing; cleanly resizes with global_ring!)
    alloc_shared_arena(global_ring);

    const size_t max_tiles = static_cast<size_t>(kMaxSlotsCap) + (static_cast<size_t>(R) * 6 + 63) / 64;
    max_swa_segs = 2 * kMaxSlotsCap + (R + SWA_WIN - 1) / SWA_WIN;
    INKD_CUDA_CHECK(cudaMalloc(&d_rpos, static_cast<size_t>(R) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_rseg, static_cast<size_t>(R) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_rslot, static_cast<size_t>(R) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_segs, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg)));
    INKD_CUDA_CHECK(cudaMalloc(&d_global_segs, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg)));
    INKD_CUDA_CHECK(cudaMalloc(&d_conv_segs, static_cast<size_t>(kMaxSlotsCap) * sizeof(int4)));
    INKD_CUDA_CHECK(cudaMalloc(&d_tiles, max_tiles * sizeof(int2)));
    INKD_CUDA_CHECK(cudaMalloc(&d_sample_params, static_cast<size_t>(kMaxSlotsCap) * sizeof(SlotSampleParams)));
    INKD_CUDA_CHECK(cudaMalloc(&d_sample_logprob, static_cast<size_t>(kMaxSlotsCap) * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_sample_scratch, sizeof(SampleFastScratch)));
    INKD_CUDA_CHECK(cudaMalloc(&d_mtp_verify_drafts, static_cast<size_t>(MTP_BLOCK) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_mtp_verify_out, static_cast<size_t>(MTP_BLOCK) * sizeof(MtpVerifyRowOut)));
    INKD_CUDA_CHECK(cudaMalloc(&d_qkpv_counts, 16 * KV_HEADS * sizeof(unsigned int)));
    INKD_CUDA_CHECK(cudaMemset(d_qkpv_counts, 0, 16 * KV_HEADS * sizeof(unsigned int)));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_emb_pin, static_cast<size_t>(R) * H * sizeof(uint16_t), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_rpos_pin, static_cast<size_t>(R) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_rseg_pin, static_cast<size_t>(R) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_rslot_pin, static_cast<size_t>(R) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_seg_pin, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_global_segs_pin, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_conv_segs_pin, static_cast<size_t>(kMaxSlotsCap) * sizeof(int4), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_tiles_pin, max_tiles * sizeof(int2), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_greedy_pin, MTP_BLOCK * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_sample_params_pin, static_cast<size_t>(kMaxSlotsCap) * sizeof(SlotSampleParams), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_sample_logprob_pin, static_cast<size_t>(kMaxSlotsCap) * sizeof(float), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_verify_drafts_pin, static_cast<size_t>(MTP_BLOCK) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_verify_out_pin, static_cast<size_t>(MTP_BLOCK) * sizeof(MtpVerifyRowOut), cudaHostAllocDefault));
    if (enable_batch_spec) {
        const int suffix_slots = std::max(num_slots, cfg.elastic_bank1_max_slots);
        INKD_CUDA_CHECK(cudaMalloc(&d_batch_verify_out, static_cast<size_t>(MTP_BLOCK) * sizeof(BatchVerifyRowOut)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_batch_verify_out_pin, static_cast<size_t>(MTP_BLOCK) * sizeof(BatchVerifyRowOut), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaMalloc(&d_conv_rewind_reqs, static_cast<size_t>(kMaxSlotsCap) * sizeof(int4)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_conv_rewind_reqs_pin, static_cast<size_t>(kMaxSlotsCap) * sizeof(int4), cudaHostAllocDefault));
        slot_suffix_indices.resize(static_cast<size_t>(suffix_slots));
        slot_suffix_policies.resize(static_cast<size_t>(suffix_slots));
        fprintf(stderr, "[inkd-spec] Enabled multi-slot Batched Suffix Copy-Draft (slots=%d, depth=%d, max_verify_rows=%d, conv_buf=%.1f MiB)\n",
                suffix_slots, std::max(1, std::min(3, cfg.batch_spec_depth)), kBatchSpecMaxRows,
                (conv_state_bytes + conv_hist_bytes) / double(1ull << 20));
    }
    if (cfg.lookahead_max > 0) {
        ensure_lookahead_buffers();
    }
    INKD_CUDA_CHECK(cudaMalloc(&d_one_f32, sizeof(float)));
    float one_v = 1.0f;
    INKD_CUDA_CHECK(cudaMemcpy(d_one_f32, &one_v, sizeof(float), cudaMemcpyHostToDevice));

    if (cfg.enable_mtp) {
        INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_walk_pin, MTP_BLOCK * sizeof(int), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_margin_pin, MTP_BLOCK * sizeof(float), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_pos_pin, 4 * sizeof(int), cudaHostAllocDefault));
        for (int l = 0; l < MTP_LAYERS; ++l) {
            if (l == 2) continue;  // MTP global layer 2 already allocated by alloc_global_kv_buffers()!
            const int ring = SWA_WIN + MTP_BLOCK;
            const size_t nb = static_cast<size_t>(ring) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_vc[l], nb));
        }
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_newest_f, H * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_qkpv_counts, KV_HEADS * 3 * sizeof(unsigned int)));
        INKD_CUDA_CHECK(cudaMemset(d_mtp_qkpv_counts, 0, KV_HEADS * 3 * sizeof(unsigned int)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_walk, MTP_BLOCK * sizeof(int)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_margin, MTP_BLOCK * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_pos, 4 * sizeof(int)));
    }
    if (num_slots == 1 && cfg.elastic_bank1_max_slots > 0) {
        init_elastic_bank1_pool();
    } else if (num_slots == 1 && cfg.scratch_context > 0) {
        alloc_scratch_kv_bank(cfg.scratch_context);
    }
    reset_all_banks();
}

void InklingEngine::alloc_scratch_kv_bank(int scratch_ctx) {
    if (num_slots != 1 || scratch_ctx <= 0 || standby_bank.allocated) return;
    const int s_ring = ((std::min(scratch_ctx, max_context_limit) + 63) / 64) * 64;
    if (s_ring < 1024) return;
    auto& b = standby_bank;
    const bool use_scratch_shadow = cfg.shadow_kv && cfg.kv_fp8 && dsa_enabled && (s_ring > kShadowMinCacheTokens);
    b.allocated = true;
    b.shadow_kv_active = use_scratch_shadow;
    b.global_ring = s_ring;
    b.kv_init_ring = s_ring;
    b.max_context_limit = s_ring;
    b.glob_slot_elems = static_cast<size_t>(KV_HEADS) * s_ring * HEAD_DIM;
    b.glob_slot_sf_elems = static_cast<size_t>(KV_HEADS) * s_ring;
    b.dsa_idx_k_slot_elems = static_cast<size_t>(KV_HEADS) * s_ring * kDsaR;
    b.dsa_max_blks = (s_ring / kDsaPrefixBlk) + 2;
    b.dsa_slot_sum_elems = static_cast<size_t>(KV_HEADS) * b.dsa_max_blks * HEAD_DIM;
    scratch_context_limit = s_ring;

    size_t total_bytes = 0;
    // 1) Conv states + bank-specific rewind site table
    INKD_CUDA_CHECK(cudaMalloc(&b.d_conv_state_buf, conv_state_bytes));
    INKD_CUDA_CHECK(cudaMemset(b.d_conv_state_buf, 0, conv_state_bytes));
    total_bytes += conv_state_bytes;

    std::vector<InkRewindSite> h_sites;
    h_sites.reserve(kNumLayers * 4);
    size_t state_off_f = 0;
    size_t hist_off_f = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (!dense[l].is_global) {
            const size_t nb = layer_swa_slot_elems(l) * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&b.d_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&b.d_vc[l], nb));
            total_bytes += 2 * nb;
        }
        auto reg_site = [&](float*& st_ptr, int C) {
            st_ptr = b.d_conv_state_buf + state_off_f;
            InkRewindSite rs{};
            rs.state = st_ptr;
            rs.backup = static_cast<long long>(state_off_f * sizeof(float));
            rs.hist = static_cast<long long>(hist_off_f * sizeof(float));
            rs.C = C;
            rs.pad = 0;
            h_sites.push_back(rs);
            state_off_f += 3ull * C;
            hist_off_f += static_cast<size_t>(MTP_BLOCK) * C;
        };
        reg_site(b.d_conv_k[l], KV_DIM);
        reg_site(b.d_conv_v[l], KV_DIM);
        reg_site(b.d_conv_a[l], H);
        reg_site(b.d_conv_m[l], H);
    }
    INKD_CUDA_CHECK(cudaMalloc(&b.d_rewind_sites, h_sites.size() * sizeof(InkRewindSite)));
    INKD_CUDA_CHECK(cudaMemcpy(b.d_rewind_sites, h_sites.data(), h_sites.size() * sizeof(InkRewindSite), cudaMemcpyHostToDevice));
    total_bytes += h_sites.size() * sizeof(InkRewindSite);

    // 2) 8 Global layers (ShadowKV paged hot-VRAM + lazy host slabs when enabled, else pure-VRAM FP8/BF16) + DSA_idx
    size_t glob_b = 0;
    for (int g = 0; g < 8; ++g) {
        const int l = g * 6 + 5;
        if (!use_scratch_shadow) {
            if (cfg.kv_fp8) {
                const size_t nb_fp8 = b.glob_slot_elems * sizeof(__nv_fp8_e4m3);
                const size_t nb_sf  = b.glob_slot_sf_elems * sizeof(half);
                INKD_CUDA_CHECK(cudaMalloc(&b.d_kc_fp8[g], nb_fp8));
                INKD_CUDA_CHECK(cudaMalloc(&b.d_kc_sf[g], nb_sf));
                INKD_CUDA_CHECK(cudaMalloc(&b.d_vc_fp8[g], nb_fp8));
                INKD_CUDA_CHECK(cudaMalloc(&b.d_vc_sf[g], nb_sf));
                glob_b += 2 * (nb_fp8 + nb_sf);
            } else {
                const size_t nb = b.glob_slot_elems * sizeof(uint16_t);
                INKD_CUDA_CHECK(cudaMalloc(&b.d_kc[l], nb));
                INKD_CUDA_CHECK(cudaMalloc(&b.d_vc[l], nb));
                glob_b += 2 * nb;
            }
        }
        if (dsa_enabled) {
            const size_t nb_ik = b.dsa_idx_k_slot_elems * sizeof(__nv_fp8_e4m3);
            const size_t nb_is = b.glob_slot_sf_elems * sizeof(half);
            const size_t nb_ps = b.dsa_slot_sum_elems * sizeof(float);
            INKD_CUDA_CHECK(cudaMalloc(&b.d_dsa_idx_k[g], nb_ik));
            INKD_CUDA_CHECK(cudaMalloc(&b.d_dsa_idx_ks[g], nb_is));
            INKD_CUDA_CHECK(cudaMalloc(&b.d_dsa_ksum[g], nb_ps));
            INKD_CUDA_CHECK(cudaMalloc(&b.d_dsa_vsum[g], nb_ps));
            glob_b += nb_ik + nb_is + 2 * nb_ps;
        }
    }
    if (use_scratch_shadow) {
        const int s_cache_toks = std::min(s_ring, std::max(kShadowMinCacheTokens, cfg.scratch_shadow_cache_tokens));
        b.shadow_kv.init(s_ring, s_cache_toks);
        b.shadow_kv.admit_mode = cfg.shadow_kv_admit_mode;
        b.shadow_kv.max_promote_per_head = cfg.shadow_kv_max_promote;
        glob_b += b.shadow_kv.vram_bytes();
    }
    b.global_kv_bytes = glob_b;
    total_bytes += glob_b;

    // 3) 5 MTP KV layers + f_rnn (if MTP enabled; cap L2 global ring to kMtpShadowGlobalWin=4096 -> saves 112 MiB!)
    if (cfg.enable_mtp) {
        for (int l = 0; l < MTP_LAYERS; ++l) {
            const int ring = (l == 2) ? (std::min(s_ring, kMtpShadowGlobalWin) + MTP_BLOCK) : (SWA_WIN + MTP_BLOCK);
            const size_t nb = static_cast<size_t>(ring) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&b.d_mtp_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&b.d_mtp_vc[l], nb));
            total_bytes += 2 * nb;
        }
        INKD_CUDA_CHECK(cudaMalloc(&b.d_mtp_newest_f, static_cast<size_t>(H) * sizeof(uint16_t)));
        total_bytes += static_cast<size_t>(H) * sizeof(uint16_t);
    }
    if (use_scratch_shadow) {
        fprintf(stderr,
                "[inkd-kv] Allocated Asymmetric Scratch Bank 1 (ring=%d, FP8+DSA_idx+ShadowKV(hot=%d)%s): %.2f GiB (isolates <=%d-tok side-calls from Bank 0!)\n",
                s_ring, b.shadow_kv.cache_tokens, cfg.enable_mtp ? "+MTP" : "",
                total_bytes / double(1ull << 30), s_ring);
    } else {
        fprintf(stderr,
                "[inkd-kv] Allocated Asymmetric Scratch Bank 1 (ring=%d, pure-VRAM %s%s%s): %.2f GiB (isolates <=%d-tok side-calls from Bank 0!)\n",
                s_ring, cfg.kv_fp8 ? "FP8" : "BF16", dsa_enabled ? "+DSA_idx" : "",
                cfg.enable_mtp ? "+MTP" : "", total_bytes / double(1ull << 30), s_ring);
    }
}

static void* alloc_pageable_aligned(size_t bytes) {
    const size_t sz = (bytes + 4095ull) & ~4095ull;
    void* p = std::aligned_alloc(4096, sz ? sz : 4096ull);
    if (!p) throw std::bad_alloc();
    return p;
}

void InklingEngine::free_scratch_kv_bank() {
    auto& b = standby_bank;
    if (!b.allocated) return;
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    for (int i = 0; i < kPromptCkptCap; ++i) {
        auto& c = b.prompt_ckpts[i];
        if (c.h_swa_kv)       { std::free(c.h_swa_kv);       c.h_swa_kv = nullptr; }
        if (c.h_conv_state)   { std::free(c.h_conv_state);   c.h_conv_state = nullptr; }
        if (c.h_mtp_swa_kv)   { std::free(c.h_mtp_swa_kv);   c.h_mtp_swa_kv = nullptr; }
        if (c.h_mtp_glob_kv)  { std::free(c.h_mtp_glob_kv);  c.h_mtp_glob_kv = nullptr; }
        if (c.h_mtp_newest_f) { std::free(c.h_mtp_newest_f); c.h_mtp_newest_f = nullptr; }
        c.valid = false;
        c.tokens.clear();
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (b.d_kc[l]) { cudaFree(b.d_kc[l]); b.d_kc[l] = nullptr; }
        if (b.d_vc[l]) { cudaFree(b.d_vc[l]); b.d_vc[l] = nullptr; }
    }
    for (int g = 0; g < 8; ++g) {
        if (b.d_kc_fp8[g])    { cudaFree(b.d_kc_fp8[g]);    b.d_kc_fp8[g] = nullptr; }
        if (b.d_kc_sf[g])     { cudaFree(b.d_kc_sf[g]);     b.d_kc_sf[g] = nullptr; }
        if (b.d_vc_fp8[g])    { cudaFree(b.d_vc_fp8[g]);    b.d_vc_fp8[g] = nullptr; }
        if (b.d_vc_sf[g])     { cudaFree(b.d_vc_sf[g]);     b.d_vc_sf[g] = nullptr; }
        if (b.d_dsa_idx_k[g]) { cudaFree(b.d_dsa_idx_k[g]); b.d_dsa_idx_k[g] = nullptr; }
        if (b.d_dsa_idx_ks[g]){ cudaFree(b.d_dsa_idx_ks[g]);b.d_dsa_idx_ks[g] = nullptr; }
        if (b.d_dsa_ksum[g])  { cudaFree(b.d_dsa_ksum[g]);  b.d_dsa_ksum[g] = nullptr; }
        if (b.d_dsa_vsum[g])  { cudaFree(b.d_dsa_vsum[g]);  b.d_dsa_vsum[g] = nullptr; }
    }
    if (b.d_conv_state_buf) { cudaFree(b.d_conv_state_buf); b.d_conv_state_buf = nullptr; }
    if (b.d_rewind_sites)   { cudaFree(b.d_rewind_sites);   b.d_rewind_sites = nullptr; }
    for (int l = 0; l < MTP_LAYERS; ++l) {
        if (b.d_mtp_kc[l]) { cudaFree(b.d_mtp_kc[l]); b.d_mtp_kc[l] = nullptr; }
        if (b.d_mtp_vc[l]) { cudaFree(b.d_mtp_vc[l]); b.d_mtp_vc[l] = nullptr; }
    }
    if (b.d_mtp_newest_f) { cudaFree(b.d_mtp_newest_f); b.d_mtp_newest_f = nullptr; }
    b.shadow_kv.free_all();
    b.shadow_kv_active = false;
    b.allocated = false;
    scratch_context_limit = 0;
}

void InklingEngine::swap_live_with_standby() {
    auto& b = standby_bank;
    std::swap(shadow_kv_active, b.shadow_kv_active);
    std::swap(global_ring, b.global_ring);
    std::swap(kv_init_ring, b.kv_init_ring);
    std::swap(max_context_limit, b.max_context_limit);
    std::swap(dsa_max_blks, b.dsa_max_blks);
    std::swap(glob_slot_elems, b.glob_slot_elems);
    std::swap(glob_slot_sf_elems, b.glob_slot_sf_elems);
    std::swap(dsa_idx_k_slot_elems, b.dsa_idx_k_slot_elems);
    std::swap(dsa_slot_sum_elems, b.dsa_slot_sum_elems);
    std::swap(global_kv_bytes, b.global_kv_bytes);

    for (int l = 0; l < kNumLayers; ++l) {
        std::swap(d_kc[l], b.d_kc[l]);
        std::swap(d_vc[l], b.d_vc[l]);
        std::swap(d_conv_k[l], b.d_conv_k[l]);
        std::swap(d_conv_v[l], b.d_conv_v[l]);
        std::swap(d_conv_a[l], b.d_conv_a[l]);
        std::swap(d_conv_m[l], b.d_conv_m[l]);
    }
    for (int g = 0; g < 8; ++g) {
        std::swap(d_kc_fp8[g], b.d_kc_fp8[g]);
        std::swap(d_kc_sf[g], b.d_kc_sf[g]);
        std::swap(d_vc_fp8[g], b.d_vc_fp8[g]);
        std::swap(d_vc_sf[g], b.d_vc_sf[g]);
        std::swap(d_dsa_idx_k[g], b.d_dsa_idx_k[g]);
        std::swap(d_dsa_idx_ks[g], b.d_dsa_idx_ks[g]);
        std::swap(d_dsa_ksum[g], b.d_dsa_ksum[g]);
        std::swap(d_dsa_vsum[g], b.d_dsa_vsum[g]);
        std::swap(dsa_prefix_blks_done[g], b.dsa_prefix_blks_done[g]);
        slot_dsa_blks_done[0][g] = dsa_prefix_blks_done[g];
    }
    std::swap(d_conv_state_buf, b.d_conv_state_buf);
    std::swap(d_rewind_sites, b.d_rewind_sites);
    for (int l = 0; l < MTP_LAYERS; ++l) {
        std::swap(d_mtp_kc[l], b.d_mtp_kc[l]);
        std::swap(d_mtp_vc[l], b.d_mtp_vc[l]);
    }
    std::swap(d_mtp_newest_f, b.d_mtp_newest_f);

    std::swap(cur_pos, b.cur_pos);
    std::swap(mtp_pos, b.mtp_pos);
    std::swap(slot_pos[0], b.slot_pos0);
    std::swap(slot_last_p_loop[0], b.slot_last_p_loop0);
    std::swap(slot_last_loop_action[0], b.slot_last_loop_action0);
    std::swap(slot_stochastic_halt[0], b.slot_stochastic_halt0);
    for (int i = 0; i < kPromptCkptCap; ++i) {
        std::swap(prompt_ckpts[i], b.prompt_ckpts[i]);
    }
    std::swap(prompt_ckpt_seq, b.prompt_ckpt_seq);
    std::swap(suffix_index, b.suffix_index);
    std::swap(suffix_policy, b.suffix_policy);
    shadow_kv.swap(b.shadow_kv);
}

void InklingEngine::init_elastic_bank1_pool() {
    if (num_slots != 1 || cfg.elastic_bank1_max_slots <= 0) return;
    if (!cfg.kv_fp8) {
        throw std::runtime_error("--elastic-bank1-max-slots > 0 requires --kv-fp8 1");
    }
    auto align64 = [](int n) -> int { return ((n + 63) / 64) * 64; };
    auto next_pow2 = [](int v) -> int {
        int r = 1024;
        while (r < v && r < (1 << 29)) r <<= 1;
        return r;
    };
    elastic_b1.enabled = true;
    elastic_b1.max_slots = std::max(1, std::min(kMaxSlotsCap, cfg.elastic_bank1_max_slots));
    elastic_b1.init_ring = next_pow2(std::max(1024, cfg.elastic_bank1_init_ring));
    elastic_b1.total_context = align64(std::max(elastic_b1.init_ring, cfg.elastic_bank1_total_context));
    scratch_context_limit = elastic_b1.total_context;

    int li = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (!dense[l].is_global) {
            elastic_b1.local_layer_idx[l] = li++;
        } else {
            elastic_b1.local_layer_idx[l] = -1;
        }
    }

    // Fixed-address tiny descriptor tables (~10 KiB total): allocated once, updated in-place -> 0 Bank-0 graph drift!
    INKD_CUDA_CHECK(cudaMalloc(&elastic_b1.d_swa_descs,
        static_cast<size_t>(ElasticBank1Pool::kNumLocalLayers) * kMaxSlotsCap * sizeof(ElasticSlotSwaDesc)));
    INKD_CUDA_CHECK(cudaMemset(elastic_b1.d_swa_descs, 0,
        static_cast<size_t>(ElasticBank1Pool::kNumLocalLayers) * kMaxSlotsCap * sizeof(ElasticSlotSwaDesc)));
    INKD_CUDA_CHECK(cudaMalloc(&elastic_b1.d_glob_descs,
        static_cast<size_t>(8) * kMaxSlotsCap * sizeof(ElasticSlotGlobalDesc)));
    INKD_CUDA_CHECK(cudaMemset(elastic_b1.d_glob_descs, 0,
        static_cast<size_t>(8) * kMaxSlotsCap * sizeof(ElasticSlotGlobalDesc)));

    fprintf(stderr,
            "[inkd-elastic] Initialized Elastic Bank-1 Pool (max_slots=%d, total_context=%d, init_ring=%d, "
            "idle_vram=0.00 GiB, per_slot_init=%.3f GiB)\n",
            elastic_b1.max_slots, elastic_b1.total_context, elastic_b1.init_ring,
            (static_cast<double>(ElasticBank1Pool::kNumLocalLayers) * 2.0 * swa_slot_elems * sizeof(uint16_t) +
             static_cast<double>(estimate_elastic_slot_global_bytes(elastic_b1.init_ring))) / double(1ull << 30));
}

void InklingEngine::free_elastic_bank1_pool() {
    if (!elastic_b1.enabled) return;
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    for (int s = 0; s < elastic_b1.max_slots; ++s) {
        if (elastic_b1.slots[s].allocated) {
            auto& sl = elastic_b1.slots[s];
            if (sl.d_swa_slab) { cudaFree(sl.d_swa_slab); sl.d_swa_slab = nullptr; }
            for (int g = 0; g < 8; ++g) {
                if (sl.d_kc_fp8[g])    { cudaFree(sl.d_kc_fp8[g]);    sl.d_kc_fp8[g] = nullptr; }
                if (sl.d_kc_sf[g])     { cudaFree(sl.d_kc_sf[g]);     sl.d_kc_sf[g] = nullptr; }
                if (sl.d_vc_fp8[g])    { cudaFree(sl.d_vc_fp8[g]);    sl.d_vc_fp8[g] = nullptr; }
                if (sl.d_vc_sf[g])     { cudaFree(sl.d_vc_sf[g]);     sl.d_vc_sf[g] = nullptr; }
                if (sl.d_dsa_idx_k[g]) { cudaFree(sl.d_dsa_idx_k[g]); sl.d_dsa_idx_k[g] = nullptr; }
                if (sl.d_dsa_idx_ks[g]){ cudaFree(sl.d_dsa_idx_ks[g]);sl.d_dsa_idx_ks[g] = nullptr; }
                if (sl.d_dsa_ksum[g])  { cudaFree(sl.d_dsa_ksum[g]);  sl.d_dsa_ksum[g] = nullptr; }
                if (sl.d_dsa_vsum[g])  { cudaFree(sl.d_dsa_vsum[g]);  sl.d_dsa_vsum[g] = nullptr; }
            }
            sl = ElasticBank1Slot{};
        }
    }
    elastic_bank1_free_conv();
    if (elastic_b1.d_swa_descs)  { cudaFree(elastic_b1.d_swa_descs);  elastic_b1.d_swa_descs = nullptr; }
    if (elastic_b1.d_glob_descs) { cudaFree(elastic_b1.d_glob_descs); elastic_b1.d_glob_descs = nullptr; }
    elastic_b1.enabled = false;
    scratch_context_limit = 0;
}

size_t InklingEngine::estimate_elastic_slot_global_bytes(int ring_cap) const {
    const size_t g_el = static_cast<size_t>(KV_HEADS) * ring_cap * HEAD_DIM;
    const size_t g_sf = static_cast<size_t>(KV_HEADS) * ring_cap;
    const size_t d_ik = static_cast<size_t>(KV_HEADS) * ring_cap * kDsaR;
    const int d_blks = (ring_cap / kDsaPrefixBlk) + 2;
    const size_t d_sum = static_cast<size_t>(KV_HEADS) * d_blks * HEAD_DIM;
    size_t per_g = 2ull * g_el * sizeof(__nv_fp8_e4m3) + 2ull * g_sf * sizeof(half);
    if (dsa_enabled) {
        per_g += d_ik * sizeof(__nv_fp8_e4m3) + g_sf * sizeof(half) + 2ull * d_sum * sizeof(float);
    }
    return 8ull * per_g;
}

void InklingEngine::sync_elastic_bank1_descs() {
    if (!elastic_b1.enabled || !elastic_b1.d_swa_descs || !elastic_b1.d_glob_descs) return;
    ElasticSlotSwaDesc h_swa[ElasticBank1Pool::kNumLocalLayers * kMaxSlotsCap] = {};
    ElasticSlotGlobalDesc h_glob[8 * kMaxSlotsCap] = {};
    for (int s = 0; s < elastic_b1.max_slots; ++s) {
        const auto& sl = elastic_b1.slots[s];
        if (!sl.allocated) continue;
        for (int li = 0; li < ElasticBank1Pool::kNumLocalLayers; ++li) {
            uint16_t* kptr = sl.d_swa_slab + static_cast<size_t>(2 * li + 0) * swa_slot_elems;
            uint16_t* vptr = sl.d_swa_slab + static_cast<size_t>(2 * li + 1) * swa_slot_elems;
            h_swa[li * kMaxSlotsCap + s] = ElasticSlotSwaDesc{kptr, vptr};
        }
        for (int g = 0; g < 8; ++g) {
            h_glob[g * kMaxSlotsCap + s] = ElasticSlotGlobalDesc{
                sl.d_kc_fp8[g], sl.d_kc_sf[g], sl.d_vc_fp8[g], sl.d_vc_sf[g],
                sl.d_dsa_idx_k[g], sl.d_dsa_idx_ks[g], sl.d_dsa_ksum[g], sl.d_dsa_vsum[g],
                sl.ring, sl.dsa_max_blks, 0, 0
            };
        }
    }
    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    INKD_CUDA_CHECK(cudaMemcpyAsync(
        elastic_b1.d_swa_descs, h_swa, sizeof(h_swa), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(
        elastic_b1.d_glob_descs, h_glob, sizeof(h_glob), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
}

void InklingEngine::elastic_bank1_ensure_conv() {
    if (!elastic_b1.enabled || elastic_b1.d_conv_state_buf != nullptr) return;
    const size_t nb = static_cast<size_t>(elastic_b1.max_slots) * conv_slot_bytes;
    INKD_CUDA_CHECK(cudaMalloc(&elastic_b1.d_conv_state_buf, nb));
    INKD_CUDA_CHECK(cudaMemset(elastic_b1.d_conv_state_buf, 0, nb));
    if (cfg.batch_suffix_draft) {
        INKD_CUDA_CHECK(cudaMalloc(&elastic_b1.d_conv_bak_buf, nb));
        INKD_CUDA_CHECK(cudaMemset(elastic_b1.d_conv_bak_buf, 0, nb));
    }
    elastic_b1.conv_bytes = nb;

    std::vector<InkRewindSite> h_sites;
    h_sites.reserve(kNumLayers * 4);
    size_t state_off_f = 0;
    size_t hist_off_f = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        auto reg_site = [&](float*& st_ptr, int C) {
            st_ptr = elastic_b1.d_conv_state_buf + state_off_f;
            InkRewindSite rs{};
            rs.state = st_ptr;
            rs.backup = static_cast<long long>(state_off_f * sizeof(float));
            rs.hist = static_cast<long long>(hist_off_f * sizeof(float));
            rs.C = C;
            rs.pad = 0;
            h_sites.push_back(rs);
            state_off_f += static_cast<size_t>(elastic_b1.max_slots) * 3ull * C;
            hist_off_f += static_cast<size_t>(conv_hist_cap_rows) * C;
        };
        reg_site(elastic_b1.d_conv_k[l], KV_DIM);
        reg_site(elastic_b1.d_conv_v[l], KV_DIM);
        reg_site(elastic_b1.d_conv_a[l], H);
        reg_site(elastic_b1.d_conv_m[l], H);
    }
    INKD_CUDA_CHECK(cudaMalloc(&elastic_b1.d_rewind_sites, h_sites.size() * sizeof(InkRewindSite)));
    INKD_CUDA_CHECK(cudaMemcpy(elastic_b1.d_rewind_sites, h_sites.data(),
                               h_sites.size() * sizeof(InkRewindSite), cudaMemcpyHostToDevice));
    if (elastic_bank1_active) {
        d_conv_state_buf = elastic_b1.d_conv_state_buf;
        d_conv_bak_buf = elastic_b1.d_conv_bak_buf;
        d_rewind_sites = elastic_b1.d_rewind_sites;
        conv_state_bytes = elastic_b1.conv_bytes;
        for (int l = 0; l < kNumLayers; ++l) {
            d_conv_k[l] = elastic_b1.d_conv_k[l];
            d_conv_v[l] = elastic_b1.d_conv_v[l];
            d_conv_a[l] = elastic_b1.d_conv_a[l];
            d_conv_m[l] = elastic_b1.d_conv_m[l];
        }
    }
}

void InklingEngine::elastic_bank1_free_conv() {
    if (elastic_b1.d_conv_state_buf) { cudaFree(elastic_b1.d_conv_state_buf); elastic_b1.d_conv_state_buf = nullptr; }
    if (elastic_b1.d_conv_bak_buf)   { cudaFree(elastic_b1.d_conv_bak_buf);   elastic_b1.d_conv_bak_buf = nullptr; }
    if (elastic_b1.d_rewind_sites)   { cudaFree(elastic_b1.d_rewind_sites);   elastic_b1.d_rewind_sites = nullptr; }
    elastic_b1.conv_bytes = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        elastic_b1.d_conv_k[l] = nullptr;
        elastic_b1.d_conv_v[l] = nullptr;
        elastic_b1.d_conv_a[l] = nullptr;
        elastic_b1.d_conv_m[l] = nullptr;
    }
    if (elastic_bank1_active) {
        d_conv_state_buf = nullptr;
        d_conv_bak_buf = nullptr;
        d_rewind_sites = nullptr;
        conv_state_bytes = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            d_conv_k[l] = nullptr;
            d_conv_v[l] = nullptr;
            d_conv_a[l] = nullptr;
            d_conv_m[l] = nullptr;
        }
    }
}

size_t InklingEngine::elastic_bank1_alloc_slot(int slot, int min_ring, size_t* out_evicted) {
    if (out_evicted) *out_evicted = 0;
    if (!elastic_b1.enabled) throw std::runtime_error("Elastic Bank-1 Pool is not enabled");
    if (slot < 0 || slot >= elastic_b1.max_slots) {
        throw std::runtime_error("elastic_bank1_alloc_slot: slot out of range (" + std::to_string(slot) + ")");
    }
    int req_ring = elastic_b1.init_ring;
    while (req_ring < min_ring && req_ring < elastic_b1.total_context) {
        req_ring <<= 1;
    }
    req_ring = ((req_ring + 63) / 64) * 64;
    if (req_ring > elastic_b1.total_context) {
        throw std::runtime_error("elastic_bank1_alloc_slot: requested ring " + std::to_string(req_ring) +
                                 " exceeds total_context " + std::to_string(elastic_b1.total_context));
    }

    auto& sl = elastic_b1.slots[slot];
    if (sl.allocated) {
        if (req_ring > sl.ring) {
            return elastic_bank1_grow_slot(slot, req_ring, out_evicted);
        }
        return sl.swa_bytes + sl.global_bytes;
    }
    if (elastic_b1.total_ring_tokens() + req_ring > elastic_b1.total_context) {
        throw std::runtime_error("Bank-1 elastic total_context budget exceeded (" +
                                 std::to_string(elastic_b1.total_ring_tokens()) + " + " +
                                 std::to_string(req_ring) + " > " + std::to_string(elastic_b1.total_context) + ")");
    }

    auto t0 = std::chrono::steady_clock::now();
    INKD_CUDA_CHECK(cudaDeviceSynchronize());

    const size_t swa_b = static_cast<size_t>(ElasticBank1Pool::kNumLocalLayers) * 2ull * swa_slot_elems * sizeof(uint16_t);
    const size_t glob_b = estimate_elastic_slot_global_bytes(req_ring);
    const bool need_conv_alloc = (elastic_b1.d_conv_state_buf == nullptr);
    const size_t conv_b = need_conv_alloc
        ? (static_cast<size_t>(elastic_b1.max_slots) * conv_slot_bytes * (cfg.batch_suffix_draft ? 2ull : 1ull)) : 0ull;
    const int old_max_ring = elastic_b1.max_allocated_ring();
    const bool need_arena_grow = (d_shared_arena != nullptr) && (req_ring > arena_ring_cap);
    size_t arena_extra = 0;
    if (need_arena_grow) {
        int tmp_m = dsa_m_tile;
        size_t tmp_c = max_attn_chunks;
        const size_t new_ab = compute_shared_arena_bytes(req_ring, tmp_m, tmp_c);
        if (new_ab > shared_arena_bytes) arena_extra = new_ab - shared_arena_bytes;
    }

    const size_t needed_b = swa_b + glob_b + conv_b + arena_extra;
    const size_t headroom_b = (expert_store.safety_headroom_bytes > 0)
        ? expert_store.safety_headroom_bytes
        : static_cast<size_t>(std::max(0.0, cfg.vram_headroom_gib) * (1024.0 * 1024.0 * 1024.0));
    const size_t target_free = needed_b + headroom_b + (64ull << 20);
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t evicted_b = 0;
    if (free_b < target_free) {
        evicted_b = expert_store.evict_vram_chunks(target_free - free_b);
        elastic_b1.stat_vram_evicted_bytes += evicted_b;
    }

    auto alloc_evict = [&](void** dst, size_t nbytes) {
        cudaError_t err = cudaMalloc(dst, nbytes);
        if (err == cudaSuccess) return;
        (void)cudaGetLastError();
        const size_t got = expert_store.evict_vram_chunks(nbytes + (64ull << 20));
        evicted_b += got;
        elastic_b1.stat_vram_evicted_bytes += got;
        if (got > 0) {
            err = cudaMalloc(dst, nbytes);
            if (err == cudaSuccess) return;
        }
        throw std::runtime_error(std::string("CUDA OOM in elastic_bank1_alloc_slot allocating ") +
                                 std::to_string(nbytes) + " bytes: " + cudaGetErrorString(err));
    };

    if (need_arena_grow) {
        clear_graph_caches();
        alloc_shared_arena(req_ring);
    } else if (need_conv_alloc || req_ring > old_max_ring) {
        clear_bank1_graph_caches();
    }

    if (elastic_b1.d_conv_state_buf == nullptr) {
        elastic_bank1_ensure_conv();
    }

    try {
        alloc_evict(reinterpret_cast<void**>(&sl.d_swa_slab), swa_b);
        sl.swa_bytes = swa_b;
        const size_t g_el = static_cast<size_t>(KV_HEADS) * req_ring * HEAD_DIM;
        const size_t g_sf = static_cast<size_t>(KV_HEADS) * req_ring;
        const size_t d_ik = static_cast<size_t>(KV_HEADS) * req_ring * kDsaR;
        const int d_blks = (req_ring / kDsaPrefixBlk) + 2;
        const size_t d_sum = static_cast<size_t>(KV_HEADS) * d_blks * HEAD_DIM;
        for (int g = 0; g < 8; ++g) {
            alloc_evict(reinterpret_cast<void**>(&sl.d_kc_fp8[g]), g_el * sizeof(__nv_fp8_e4m3));
            alloc_evict(reinterpret_cast<void**>(&sl.d_kc_sf[g]),  g_sf * sizeof(half));
            alloc_evict(reinterpret_cast<void**>(&sl.d_vc_fp8[g]), g_el * sizeof(__nv_fp8_e4m3));
            alloc_evict(reinterpret_cast<void**>(&sl.d_vc_sf[g]),  g_sf * sizeof(half));
            if (dsa_enabled) {
                alloc_evict(reinterpret_cast<void**>(&sl.d_dsa_idx_k[g]),  d_ik * sizeof(__nv_fp8_e4m3));
                alloc_evict(reinterpret_cast<void**>(&sl.d_dsa_idx_ks[g]), g_sf * sizeof(half));
                alloc_evict(reinterpret_cast<void**>(&sl.d_dsa_ksum[g]),   d_sum * sizeof(float));
                alloc_evict(reinterpret_cast<void**>(&sl.d_dsa_vsum[g]),   d_sum * sizeof(float));
            }
        }
        sl.allocated = true;
        sl.ring = req_ring;
        sl.dsa_max_blks = d_blks;
        sl.pos = 0;
        sl.last_p_loop = 0.0f;
        sl.last_loop_action = 0;
        for (int g = 0; g < 8; ++g) sl.dsa_blks_done[g] = 0;
        sl.global_bytes = glob_b;
    } catch (...) {
        if (sl.d_swa_slab) { cudaFree(sl.d_swa_slab); sl.d_swa_slab = nullptr; }
        for (int g = 0; g < 8; ++g) {
            if (sl.d_kc_fp8[g])    { cudaFree(sl.d_kc_fp8[g]);    sl.d_kc_fp8[g] = nullptr; }
            if (sl.d_kc_sf[g])     { cudaFree(sl.d_kc_sf[g]);     sl.d_kc_sf[g] = nullptr; }
            if (sl.d_vc_fp8[g])    { cudaFree(sl.d_vc_fp8[g]);    sl.d_vc_fp8[g] = nullptr; }
            if (sl.d_vc_sf[g])     { cudaFree(sl.d_vc_sf[g]);     sl.d_vc_sf[g] = nullptr; }
            if (sl.d_dsa_idx_k[g]) { cudaFree(sl.d_dsa_idx_k[g]); sl.d_dsa_idx_k[g] = nullptr; }
            if (sl.d_dsa_idx_ks[g]){ cudaFree(sl.d_dsa_idx_ks[g]);sl.d_dsa_idx_ks[g] = nullptr; }
            if (sl.d_dsa_ksum[g])  { cudaFree(sl.d_dsa_ksum[g]);  sl.d_dsa_ksum[g] = nullptr; }
            if (sl.d_dsa_vsum[g])  { cudaFree(sl.d_dsa_vsum[g]);  sl.d_dsa_vsum[g] = nullptr; }
        }
        sl = ElasticBank1Slot{};
        if (elastic_b1.allocated_slots_count() == 0) elastic_bank1_free_conv();
        throw;
    }

    sync_elastic_bank1_descs();
    if (elastic_b1.d_rewind_sites) {
        cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
        dim3 grd((3 * H + 255) / 256, kNumLayers * 4, 1);
        ink_zero_conv_slot<<<grd, 256, 0, st>>>(
            reinterpret_cast<const InkRewindSite*>(elastic_b1.d_rewind_sites), kNumLayers * 4, slot);
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    if (elastic_bank1_active) {
        slot_pos[slot] = 0;
        slot_last_p_loop[slot] = 0.0f;
        slot_last_loop_action[slot] = 0;
        slot_stochastic_halt[slot] = 0u;
        for (int g = 0; g < 8; ++g) slot_dsa_blks_done[slot][g] = 0;
    }
    elastic_b1.stat_scale_ups++;
    if (out_evicted) *out_evicted = evicted_b;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr,
            "[inkd-elastic] Scale-UP slot=%d ring=%d (alloc=%d/%d, tot_ring=%d/%d, slot=%.2f GiB, "
            "evicted=%.2f GiB, free=%.2f GiB) in %.1fms\n",
            slot, sl.ring, elastic_b1.allocated_slots_count(), elastic_b1.max_slots,
            elastic_b1.total_ring_tokens(), elastic_b1.total_context,
            (sl.swa_bytes + sl.global_bytes) / double(1ull << 30),
            evicted_b / double(1ull << 30), free_b / double(1ull << 30), ms);
    return sl.swa_bytes + sl.global_bytes;
}

size_t InklingEngine::elastic_bank1_grow_slot(int slot, int needed_pos, size_t* out_evicted) {
    if (out_evicted) *out_evicted = 0;
    if (!elastic_b1.enabled) throw std::runtime_error("Elastic Bank-1 Pool is not enabled");
    if (slot < 0 || slot >= elastic_b1.max_slots) {
        throw std::runtime_error("elastic_bank1_grow_slot: slot out of range");
    }
    auto& sl = elastic_b1.slots[slot];
    if (!sl.allocated) {
        return elastic_bank1_alloc_slot(slot, needed_pos, out_evicted);
    }
    if (needed_pos <= sl.ring) return sl.swa_bytes + sl.global_bytes;

    const int old_ring = sl.ring;
    int new_ring = old_ring;
    while (new_ring < needed_pos && new_ring < elastic_b1.total_context) {
        new_ring <<= 1;
    }
    new_ring = std::min(elastic_b1.total_context, ((new_ring + 63) / 64) * 64);
    if (new_ring < needed_pos) {
        throw std::runtime_error("Bank-1 slot " + std::to_string(slot) + " needed_pos=" +
                                 std::to_string(needed_pos) + " exceeds total_context=" +
                                 std::to_string(elastic_b1.total_context));
    }
    const int other_rings = elastic_b1.total_ring_tokens() - old_ring;
    if (other_rings + new_ring > elastic_b1.total_context) {
        throw std::runtime_error("Bank-1 elastic total_context budget exceeded on grow (" +
                                 std::to_string(other_rings) + " + " + std::to_string(new_ring) +
                                 " > " + std::to_string(elastic_b1.total_context) + ")");
    }

    auto t0 = std::chrono::steady_clock::now();
    INKD_CUDA_CHECK(cudaDeviceSynchronize());

    const int P = elastic_bank1_active ? slot_pos[slot] : sl.pos;
    const int old_blks = sl.dsa_max_blks;
    const int new_blks = (new_ring / kDsaPrefixBlk) + 2;
    const size_t new_glob_b = estimate_elastic_slot_global_bytes(new_ring);
    const size_t extra_b = (new_glob_b > sl.global_bytes) ? (new_glob_b - sl.global_bytes) : 0ull;
    // Peak transient overlap during one-tensor-at-a-time resize is 1 largest tensor (kc_fp8 of 1 layer)
    const size_t one_tensor_b = static_cast<size_t>(KV_HEADS) * new_ring * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const bool need_arena_grow = (d_shared_arena != nullptr) && (new_ring > arena_ring_cap);
    size_t arena_extra = 0;
    if (need_arena_grow) {
        int tmp_m = dsa_m_tile;
        size_t tmp_c = max_attn_chunks;
        const size_t new_ab = compute_shared_arena_bytes(new_ring, tmp_m, tmp_c);
        if (new_ab > shared_arena_bytes) arena_extra = new_ab - shared_arena_bytes;
    }

    const size_t headroom_b = (expert_store.safety_headroom_bytes > 0)
        ? expert_store.safety_headroom_bytes
        : static_cast<size_t>(std::max(0.0, cfg.vram_headroom_gib) * (1024.0 * 1024.0 * 1024.0));
    const size_t target_free = extra_b + one_tensor_b + arena_extra + headroom_b + (64ull << 20);
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t evicted_b = 0;
    if (free_b < target_free) {
        evicted_b = expert_store.evict_vram_chunks(target_free - free_b);
        elastic_b1.stat_vram_evicted_bytes += evicted_b;
    }

    const int old_max_ring = elastic_b1.max_allocated_ring();
    if (need_arena_grow) {
        clear_graph_caches();
        alloc_shared_arena(new_ring);
    } else if (new_ring > old_max_ring) {
        clear_bank1_graph_caches();
    }

    auto alloc_evict = [&](void** dst, size_t nbytes) {
        cudaError_t err = cudaMalloc(dst, nbytes);
        if (err == cudaSuccess) return;
        (void)cudaGetLastError();
        const size_t got = expert_store.evict_vram_chunks(nbytes + (64ull << 20));
        evicted_b += got;
        elastic_b1.stat_vram_evicted_bytes += got;
        if (got > 0) {
            err = cudaMalloc(dst, nbytes);
            if (err == cudaSuccess) return;
        }
        throw std::runtime_error(std::string("CUDA OOM in elastic_bank1_grow_slot allocating ") +
                                 std::to_string(nbytes) + " bytes: " + cudaGetErrorString(err));
    };

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    auto grow_2d = [&](auto*& ptr, size_t elem_w) {
        using ElemT = typename std::remove_pointer<typename std::remove_reference<decltype(ptr)>::type>::type;
        ElemT* np = nullptr;
        alloc_evict(reinterpret_cast<void**>(&np), static_cast<size_t>(KV_HEADS) * new_ring * elem_w * sizeof(ElemT));
        const int cp = std::min(P, old_ring);
        if (cp > 0 && ptr != nullptr) {
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                np, static_cast<size_t>(new_ring) * elem_w * sizeof(ElemT),
                ptr, static_cast<size_t>(old_ring) * elem_w * sizeof(ElemT),
                static_cast<size_t>(cp) * elem_w * sizeof(ElemT), KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        if (ptr) INKD_CUDA_CHECK(cudaFree(ptr));
        ptr = np;
    };
    auto grow_sum = [&](float*& ptr, int g) {
        float* np = nullptr;
        alloc_evict(reinterpret_cast<void**>(&np), static_cast<size_t>(KV_HEADS) * new_blks * HEAD_DIM * sizeof(float));
        const int blks = elastic_bank1_active ? slot_dsa_blks_done[slot][g] : sl.dsa_blks_done[g];
        if (blks > 0 && ptr != nullptr) {
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                np, static_cast<size_t>(new_blks) * HEAD_DIM * sizeof(float),
                ptr, static_cast<size_t>(old_blks) * HEAD_DIM * sizeof(float),
                static_cast<size_t>(blks + 1) * HEAD_DIM * sizeof(float), KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        if (ptr) INKD_CUDA_CHECK(cudaFree(ptr));
        ptr = np;
    };

    for (int g = 0; g < 8; ++g) {
        grow_2d(sl.d_kc_fp8[g], HEAD_DIM);
        grow_2d(sl.d_vc_fp8[g], HEAD_DIM);
        grow_2d(sl.d_kc_sf[g],  1);
        grow_2d(sl.d_vc_sf[g],  1);
        if (dsa_enabled) {
            grow_2d(sl.d_dsa_idx_k[g],  kDsaR);
            grow_2d(sl.d_dsa_idx_ks[g], 1);
            grow_sum(sl.d_dsa_ksum[g], g);
            grow_sum(sl.d_dsa_vsum[g], g);
        }
    }
    sl.ring = new_ring;
    sl.dsa_max_blks = new_blks;
    sl.global_bytes = new_glob_b;
    sync_elastic_bank1_descs();
    elastic_b1.stat_slot_grows++;
    if (out_evicted) *out_evicted = evicted_b;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr,
            "[inkd-elastic] GROW slot=%d ring %d -> %d (needed=%d, tot_ring=%d/%d, evicted=%.2f GiB, free=%.2f GiB) in %.1fms\n",
            slot, old_ring, new_ring, needed_pos, elastic_b1.total_ring_tokens(), elastic_b1.total_context,
            evicted_b / double(1ull << 30), free_b / double(1ull << 30), ms);
    return sl.swa_bytes + sl.global_bytes;
}

void InklingEngine::ensure_elastic_slot_capacity(int slot, int needed_pos) {
    if (!elastic_b1.enabled) {
        ensure_kv_capacity(needed_pos);
        return;
    }
    if (slot < 0 || slot >= elastic_b1.max_slots) {
        throw std::runtime_error("ensure_elastic_slot_capacity: slot out of range");
    }
    const auto& sl = elastic_b1.slots[slot];
    if (sl.allocated && needed_pos <= sl.ring) return;  // 0 ns fast path!
    if (!sl.allocated) {
        elastic_bank1_alloc_slot(slot, needed_pos);
    } else {
        elastic_bank1_grow_slot(slot, needed_pos);
    }
}

size_t InklingEngine::elastic_bank1_free_slot(int slot, bool promote_vram, size_t* out_promoted) {
    if (out_promoted) *out_promoted = 0;
    if (!elastic_b1.enabled) return 0;
    if (slot < 0 || slot >= elastic_b1.max_slots) {
        throw std::runtime_error("elastic_bank1_free_slot: slot out of range");
    }
    auto& sl = elastic_b1.slots[slot];
    if (!sl.allocated) return 0;

    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    clear_bank1_graph_caches();

    const size_t freed_b = sl.swa_bytes + sl.global_bytes;
    if (sl.d_swa_slab) { cudaFree(sl.d_swa_slab); sl.d_swa_slab = nullptr; }
    for (int g = 0; g < 8; ++g) {
        if (sl.d_kc_fp8[g])    { cudaFree(sl.d_kc_fp8[g]);    sl.d_kc_fp8[g] = nullptr; }
        if (sl.d_kc_sf[g])     { cudaFree(sl.d_kc_sf[g]);     sl.d_kc_sf[g] = nullptr; }
        if (sl.d_vc_fp8[g])    { cudaFree(sl.d_vc_fp8[g]);    sl.d_vc_fp8[g] = nullptr; }
        if (sl.d_vc_sf[g])     { cudaFree(sl.d_vc_sf[g]);     sl.d_vc_sf[g] = nullptr; }
        if (sl.d_dsa_idx_k[g]) { cudaFree(sl.d_dsa_idx_k[g]); sl.d_dsa_idx_k[g] = nullptr; }
        if (sl.d_dsa_idx_ks[g]){ cudaFree(sl.d_dsa_idx_ks[g]);sl.d_dsa_idx_ks[g] = nullptr; }
        if (sl.d_dsa_ksum[g])  { cudaFree(sl.d_dsa_ksum[g]);  sl.d_dsa_ksum[g] = nullptr; }
        if (sl.d_dsa_vsum[g])  { cudaFree(sl.d_dsa_vsum[g]);  sl.d_dsa_vsum[g] = nullptr; }
    }
    sl = ElasticBank1Slot{};
    if (elastic_bank1_active) {
        slot_pos[slot] = 0;
        slot_last_p_loop[slot] = 0.0f;
        slot_last_loop_action[slot] = 0;
        slot_stochastic_halt[slot] = 0u;
        for (int g = 0; g < 8; ++g) slot_dsa_blks_done[slot][g] = 0;
    }
    size_t extra_conv_freed = 0;
    if (elastic_b1.allocated_slots_count() == 0) {
        extra_conv_freed = elastic_b1.conv_bytes;
        elastic_bank1_free_conv();
    }
    sync_elastic_bank1_descs();
    elastic_b1.stat_scale_downs++;

    size_t promoted_b = 0;
    if (promote_vram) {
        promoted_b = expert_store.promote_vram_chunks(~static_cast<size_t>(0));
        elastic_b1.stat_vram_promoted_bytes += promoted_b;
    }
    if (out_promoted) *out_promoted = promoted_b;
    fprintf(stderr,
            "[inkd-elastic] Scale-DOWN freed slot=%d (%.2f GiB freed, alloc=%d/%d, tot_ring=%d/%d, promoted=%.2f GiB -> %zu VRAM experts)\n",
            slot, (freed_b + extra_conv_freed) / double(1ull << 30),
            elastic_b1.allocated_slots_count(), elastic_b1.max_slots,
            elastic_b1.total_ring_tokens(), elastic_b1.total_context,
            promoted_b / double(1ull << 30), expert_store.total_vram_experts);
    return freed_b + extra_conv_freed;
}

size_t InklingEngine::elastic_bank1_reclaim_all(int* out_freed_slots, size_t* out_promoted) {
    if (out_freed_slots) *out_freed_slots = 0;
    if (out_promoted) *out_promoted = 0;
    if (!elastic_b1.enabled) return 0;

    int freed_cnt = 0;
    size_t freed_b = 0;
    for (int s = 0; s < elastic_b1.max_slots; ++s) {
        if (elastic_b1.slots[s].allocated) {
            freed_b += elastic_bank1_free_slot(s, /*promote_vram=*/false);
            ++freed_cnt;
        }
    }
    const size_t promoted_b = expert_store.promote_vram_chunks(~static_cast<size_t>(0));
    elastic_b1.stat_vram_promoted_bytes += promoted_b;
    if (out_freed_slots) *out_freed_slots = freed_cnt;
    if (out_promoted) *out_promoted = promoted_b;
    if (freed_cnt > 0 || promoted_b > 0) {
        fprintf(stderr,
                "[inkd-elastic] Idle RECLAIM ALL: freed %d slot(s) (%.2f GiB), promoted %.2f GiB -> %zu VRAM experts (ColdNVMe=%zu)\n",
                freed_cnt, freed_b / double(1ull << 30), promoted_b / double(1ull << 30),
                expert_store.total_vram_experts, expert_store.total_nvme_experts);
    }
    return freed_b;
}

void InklingEngine::switch_kv_bank(int bank) {
    if (bank < 0 || bank > 1) throw std::runtime_error("Invalid KV bank index");
    if (bank == active_kv_bank) return;
    if (elastic_b1.enabled) {
        if (compute_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (d2h_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
        if (shadow_kv_active && shadow_kv.initialized && shadow_kv.pull_stream) {
            INKD_CUDA_CHECK(cudaStreamSynchronize(shadow_kv.pull_stream));
        }
        if (bank == 1) {
            // Save Bank-0 pointers & scalars without copying a single byte of KV!
            bank0_saved.saved = true;
            bank0_saved.shadow_kv_active = shadow_kv_active;
            bank0_saved.num_slots = num_slots;
            bank0_saved.max_context_limit = max_context_limit;
            bank0_saved.d_conv_state_buf = d_conv_state_buf;
            bank0_saved.d_conv_bak_buf = d_conv_bak_buf;
            bank0_saved.d_rewind_sites = d_rewind_sites;
            bank0_saved.conv_state_bytes = conv_state_bytes;
            for (int l = 0; l < kNumLayers; ++l) {
                bank0_saved.d_conv_k[l] = d_conv_k[l];
                bank0_saved.d_conv_v[l] = d_conv_v[l];
                bank0_saved.d_conv_a[l] = d_conv_a[l];
                bank0_saved.d_conv_m[l] = d_conv_m[l];
            }
            bank0_saved.cur_pos = cur_pos;
            bank0_saved.slot_pos0 = slot_pos[0];
            bank0_saved.slot_last_p_loop0 = slot_last_p_loop[0];
            bank0_saved.slot_last_loop_action0 = slot_last_loop_action[0];
            bank0_saved.slot_stochastic_halt0 = slot_stochastic_halt[0];
            for (int g = 0; g < 8; ++g) bank0_saved.dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];

            // Activate Elastic Bank 1
            active_kv_bank = 1;
            elastic_bank1_active = true;
            shadow_kv_active = false;
            num_slots = elastic_b1.max_slots;
            max_context_limit = elastic_b1.total_context;
            d_conv_state_buf = elastic_b1.d_conv_state_buf;
            d_conv_bak_buf = elastic_b1.d_conv_bak_buf;
            d_rewind_sites = elastic_b1.d_rewind_sites;
            conv_state_bytes = elastic_b1.conv_bytes;
            for (int l = 0; l < kNumLayers; ++l) {
                d_conv_k[l] = elastic_b1.d_conv_k[l];
                d_conv_v[l] = elastic_b1.d_conv_v[l];
                d_conv_a[l] = elastic_b1.d_conv_a[l];
                d_conv_m[l] = elastic_b1.d_conv_m[l];
            }
            for (int s = 0; s < elastic_b1.max_slots; ++s) {
                slot_pos[s] = elastic_b1.slots[s].pos;
                slot_last_p_loop[s] = elastic_b1.slots[s].last_p_loop;
                slot_last_loop_action[s] = elastic_b1.slots[s].last_loop_action;
                slot_stochastic_halt[s] = elastic_b1.slots[s].stochastic_halt;
                for (int g = 0; g < 8; ++g) slot_dsa_blks_done[s][g] = elastic_b1.slots[s].dsa_blks_done[g];
            }
            cur_pos = slot_pos[0];
            for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];
        } else {
            // Save Elastic Bank-1 slot runtime state back into elastic_b1.slots[]
            for (int s = 0; s < elastic_b1.max_slots; ++s) {
                elastic_b1.slots[s].pos = slot_pos[s];
                elastic_b1.slots[s].last_p_loop = slot_last_p_loop[s];
                elastic_b1.slots[s].last_loop_action = slot_last_loop_action[s];
                elastic_b1.slots[s].stochastic_halt = slot_stochastic_halt[s];
                for (int g = 0; g < 8; ++g) elastic_b1.slots[s].dsa_blks_done[g] = slot_dsa_blks_done[s][g];
            }
            // Restore Bank 0 bit-exact!
            active_kv_bank = 0;
            elastic_bank1_active = false;
            shadow_kv_active = bank0_saved.shadow_kv_active;
            num_slots = bank0_saved.num_slots;
            max_context_limit = bank0_saved.max_context_limit;
            d_conv_state_buf = bank0_saved.d_conv_state_buf;
            d_conv_bak_buf = bank0_saved.d_conv_bak_buf;
            d_rewind_sites = bank0_saved.d_rewind_sites;
            conv_state_bytes = bank0_saved.conv_state_bytes;
            for (int l = 0; l < kNumLayers; ++l) {
                d_conv_k[l] = bank0_saved.d_conv_k[l];
                d_conv_v[l] = bank0_saved.d_conv_v[l];
                d_conv_a[l] = bank0_saved.d_conv_a[l];
                d_conv_m[l] = bank0_saved.d_conv_m[l];
            }
            cur_pos = bank0_saved.cur_pos;
            slot_pos[0] = bank0_saved.slot_pos0;
            slot_last_p_loop[0] = bank0_saved.slot_last_p_loop0;
            slot_last_loop_action[0] = bank0_saved.slot_last_loop_action0;
            slot_stochastic_halt[0] = bank0_saved.slot_stochastic_halt0;
            for (int g = 0; g < 8; ++g) {
                slot_dsa_blks_done[0][g] = bank0_saved.dsa_prefix_blks_done[g];
                dsa_prefix_blks_done[g] = bank0_saved.dsa_prefix_blks_done[g];
            }
        }
        return;
    }
    if (!standby_bank.allocated) throw std::runtime_error("Scratch KV bank not allocated");
    if (compute_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    if (d2h_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
    if (shadow_kv_active && shadow_kv.initialized && shadow_kv.pull_stream) {
        INKD_CUDA_CHECK(cudaStreamSynchronize(shadow_kv.pull_stream));
    }
    swap_live_with_standby();
    active_kv_bank = bank;
}

void InklingEngine::reset_all_banks() {
    if (elastic_b1.enabled) {
        if (active_kv_bank != 0) switch_kv_bank(0);
        for (int s = 0; s < elastic_b1.max_slots; ++s) {
            if (elastic_b1.slots[s].allocated) {
                elastic_b1.slots[s].pos = 0;
                elastic_b1.slots[s].last_p_loop = 0.0f;
                elastic_b1.slots[s].last_loop_action = 0;
                for (int g = 0; g < 8; ++g) elastic_b1.slots[s].dsa_blks_done[g] = 0;
            }
        }
        if (elastic_b1.d_conv_state_buf && elastic_b1.conv_bytes > 0) {
            cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
            INKD_CUDA_CHECK(cudaMemsetAsync(elastic_b1.d_conv_state_buf, 0, elastic_b1.conv_bytes, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        reset_state();
        return;
    }
    if (standby_bank.allocated) {
        switch_kv_bank(1);
        reset_state();
        switch_kv_bank(0);
    }
    reset_state();
}

void InklingEngine::ensure_lookahead_buffers() {
    if (d_la_normed) return;
    INKD_CUDA_CHECK(cudaHostAlloc(&h_la_pick_pin, MTP_BLOCK * kTopK * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_normed, static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t)));
    // 8x split-K room for ink_router_tc_sk_m8<8, 4> (96 KiB)
    INKD_CUDA_CHECK(cudaMalloc(&d_la_scores, static_cast<size_t>(8) * MTP_BLOCK * kNumExperts * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_pick, static_cast<size_t>(MTP_BLOCK) * kTopK * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_wts, static_cast<size_t>(MTP_BLOCK) * kTopK * sizeof(float)));
}

void InklingEngine::prewarm_cublas() {
    // Pre-warm cuBLAS and cuBLASLt plans/kernels BEFORE expert_store.load() queries cudaMemGetInfo(),
    // so zero lazy cuBLAS/Lt library/workspace allocations happen after expert auto-packing!
    cudaStream_t st = compute_stream;
    float alpha = 1.0f, beta = 0.0f;
    INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
    const int wm_bf16 = std::min(16, cfg.max_batch_rows);
    INKD_CUDA_CHECK(cudaMemsetAsync(d_ar_out, 0, static_cast<size_t>(wm_bf16) * H * sizeof(uint16_t), st));
    INKD_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        Q_HEADS, wm_bf16, H, &alpha,
        dense[0].d_sink_w, CUDA_R_16BF, H,
        d_ar_out, CUDA_R_16BF, H, &beta,
        d_sink, CUDA_R_16BF, Q_HEADS,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (cfg.dense_fmt == DenseFormat::MXFP8 && cfg.max_batch_rows >= 16) {
        // Warm up 1 real MXFP8 kernel launch (16 rows on L0 wo) + pre-cache heuristics for max_batch_rows across all 4 shapes!
        const int wm = 16;
        INKD_CUDA_CHECK(cudaMemsetAsync(d_x_fp8, 0, static_cast<size_t>(wm) * Q_DIM * sizeof(__nv_fp8_e4m3), st));
        INKD_CUDA_CHECK(cudaMemsetAsync(d_x_mxfp8_s, 127, ink_mxfp8_scale_bytes(wm, Q_DIM), st));
        mxfp8_gemm_lt_raw(dense[0].wo, d_x_fp8, d_x_mxfp8_s, wm, d_attn_dense, st);

        const size_t ws_sz = 32ull << 20;
        auto prewarm_mxfp8_plan = [&](const LinearWeight& w, int M) {
            if (M < 16 || w.fmt != DenseFormat::MXFP8) return;
            const uint64_t key = (static_cast<uint64_t>(w.N) << 36) ^ (static_cast<uint64_t>(M) << 18) ^ static_cast<uint64_t>(w.K);
            if (lt_mxfp8_cache.find(key) != lt_mxfp8_cache.end()) return;
            LtMxfp8Plan plan{};
            INKD_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
            cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.d_mxfp8_s, sizeof(w.d_mxfp8_s)));
            INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_mxfp8_s, sizeof(d_x_mxfp8_s)));
            INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, w.K, w.N, w.K));
            INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, w.K, M, w.K));
            INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, w.N, M, w.N));
            INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.lD, CUDA_R_16BF, w.N, M, w.N));
            cublasLtMatmulPreference_t pref;
            INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            INKD_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
            cublasLtMatmulHeuristicResult_t heur;
            int ret = 0;
            INKD_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(cublas_lt, plan.desc, plan.lA, plan.lB, plan.lC, plan.lD, pref, 1, &heur, &ret));
            cublasLtMatmulPreferenceDestroy(pref);
            if (ret > 0) {
                plan.algo = heur.algo;
                lt_mxfp8_cache.emplace(key, plan);
            } else {
                cublasLtMatrixLayoutDestroy(plan.lA); cublasLtMatrixLayoutDestroy(plan.lB);
                cublasLtMatrixLayoutDestroy(plan.lC); cublasLtMatrixLayoutDestroy(plan.lD);
                cublasLtMatmulDescDestroy(plan.desc);
            }
        };
        prewarm_mxfp8_plan(dense[0].w_fused, cfg.max_batch_rows);
        prewarm_mxfp8_plan(dense[5].w_fused, cfg.max_batch_rows);
        prewarm_mxfp8_plan(dense[5].wk, cfg.max_batch_rows);
        prewarm_mxfp8_plan(dense[0].wo, cfg.max_batch_rows);
        // Execute 1 warmup launch per prefill shape so cuLibraryLoadData/cuKernelGetFunction run at init, not timed prefill!
        const int pm = cfg.max_batch_rows;
        INKD_CUDA_CHECK(cudaMemsetAsync(d_x_fp8, 0, static_cast<size_t>(pm) * Q_DIM * sizeof(__nv_fp8_e4m3), st));
        INKD_CUDA_CHECK(cudaMemsetAsync(d_x_mxfp8_s, 127, ink_mxfp8_scale_bytes(pm, Q_DIM), st));
        mxfp8_gemm_lt_raw(dense[0].w_fused, d_x_fp8, d_x_mxfp8_s, pm, d_qkvrg_out, st);
        mxfp8_gemm_lt_raw(dense[5].w_fused, d_x_fp8, d_x_mxfp8_s, pm, d_qkvrg_out, st);
        mxfp8_gemm_lt_raw(dense[5].wk, d_x_fp8, d_x_mxfp8_s, pm, d_qkvrg_out, st);
        mxfp8_gemm_lt_raw(dense[0].wo, d_x_fp8, d_x_mxfp8_s, pm, d_attn_dense, st);
        if (shared_experts.active && shared_experts.gu_proj[0].fmt == DenseFormat::NVFP4 &&
            static_cast<size_t>(pm) * 15104ull * 2ull >= static_cast<size_t>(2 * kInter) * H) {
            LinearWeight sh_gu_w{};
            sh_gu_w.fmt = DenseFormat::MXFP8;
            sh_gu_w.N = shared_experts.gu_proj[0].N;
            sh_gu_w.K = shared_experts.gu_proj[0].K;
            sh_gu_w.d_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_qkvrg_out);
            sh_gu_w.d_mxfp8_s = d_x_mxfp8_s;
            INKD_CUDA_CHECK(cudaMemsetAsync(sh_gu_w.d_fp8, 0, static_cast<size_t>(sh_gu_w.N) * sh_gu_w.K, st));
            mxfp8_gemm_lt_raw(sh_gu_w, d_x_fp8, d_x_mxfp8_s, pm, d_attn_dense, st);
            LinearWeight sh_dn_w{};
            sh_dn_w.fmt = DenseFormat::MXFP8;
            sh_dn_w.N = shared_experts.down_proj[0].N;
            sh_dn_w.K = shared_experts.down_proj[0].K;
            sh_dn_w.d_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(d_qkvrg_out);
            sh_dn_w.d_mxfp8_s = d_x_mxfp8_s;
            mxfp8_gemm_lt_raw(sh_dn_w, d_x_fp8, d_x_mxfp8_s, pm, d_attn_dense, st);
        }
        // Prewarm BF16 router + LoRA cublasGemmEx kernels for prefill M=max_batch_rows!
        INKD_CUDA_CHECK(cudaMemsetAsync(d_attn_dense, 0, static_cast<size_t>(pm) * H * sizeof(uint16_t), st));
        INKD_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            kNumExperts, pm, H, &alpha,
            dense[0].d_router_w, CUDA_R_16BF, H,
            d_attn_dense, CUDA_R_16BF, H, &beta,
            d_qkvrg_out, CUDA_R_32F, kNumExperts,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (cfg.dense_fmt == DenseFormat::FP8 && cfg.max_batch_rows >= 64) {
        INKD_CUDA_CHECK(cudaMemsetAsync(d_x_fp8, 0, static_cast<size_t>(64) * Q_DIM * sizeof(__nv_fp8_e4m3), st));
        fp8_gemm_lt_raw(dense[0].wo, d_x_fp8, 64, d_attn_dense, st);
    }
    // Pre-configure dynamic SMEM attributes at init (eliminates ~75 ms of mid-prefill cuKernelSetAttribute stalls!)
    prewarm_prompt_attn_smem();
    prewarm_dsa_prompt_smem();
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
}

void InklingEngine::clear_prompt_checkpoints() {
    for (int i = 0; i < kPromptCkptCap; ++i) {
        prompt_ckpts[i].valid = false;
        prompt_ckpts[i].pinned = false;
        prompt_ckpts[i].pos = 0;
        prompt_ckpts[i].mtp_pos = 0;
        prompt_ckpts[i].seq = 0;
        for (int g = 0; g < 8; ++g) prompt_ckpts[i].dsa_prefix_blks_done[g] = 0;
        prompt_ckpts[i].tokens.clear();
        prompt_ckpts[i].img_spans.clear();
    }
}

void InklingEngine::free_prompt_checkpoints() {
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    for (int i = 0; i < kPromptCkptCap; ++i) {
        auto& c = prompt_ckpts[i];
        if (c.h_swa_kv)       { std::free(c.h_swa_kv);       c.h_swa_kv = nullptr; }
        if (c.h_conv_state)   { std::free(c.h_conv_state);   c.h_conv_state = nullptr; }
        if (c.h_mtp_swa_kv)   { std::free(c.h_mtp_swa_kv);   c.h_mtp_swa_kv = nullptr; }
        if (c.h_mtp_glob_kv)  { std::free(c.h_mtp_glob_kv);  c.h_mtp_glob_kv = nullptr; }
        if (c.h_mtp_newest_f) { std::free(c.h_mtp_newest_f); c.h_mtp_newest_f = nullptr; }
        c.valid = false;
        c.pinned = false;
        c.pos = 0;
        c.mtp_pos = 0;
        c.seq = 0;
        for (int g = 0; g < 8; ++g) c.dsa_prefix_blks_done[g] = 0;
        c.tokens.clear();
        c.img_spans.clear();
    }
}

void InklingEngine::save_prompt_checkpoint(
    const std::vector<int>& tokens,
    const std::vector<ImageSpanMeta>& img_spans,
    bool pin_boundary
) {
    if (num_slots != 1) return;
    const int P = slot_pos[0];
    if (P <= 0 || static_cast<int>(tokens.size()) != P) return;
    if (cfg.enable_mtp && mtp_pos != P) return;

    // Pick slot:
    //   1) Reuse exact matching length if present
    //   2) First invalid slot
    //   3) LRU among unpinned slots (so multi-tool-call loops NEVER evict pinned user-turn boundaries!)
    //   4) Fallback: global LRU
    int idx = -1;
    bool reused_exact = false;
    for (int i = 0; i < kPromptCkptCap; ++i) {
        if (prompt_ckpts[i].valid && prompt_ckpts[i].pos == P) {
            idx = i;
            reused_exact = true;
            break;
        }
    }
    if (pin_boundary && !(reused_exact && prompt_ckpts[idx].pinned)) {
        // Keep at most kMaxPinnedCkpts pinned user-turn boundaries (unpin oldest pinned if full)
        int n_pinned = 0;
        int oldest_pinned = -1;
        for (int i = 0; i < kPromptCkptCap; ++i) {
            if (prompt_ckpts[i].valid && prompt_ckpts[i].pinned) {
                ++n_pinned;
                if (oldest_pinned < 0 || prompt_ckpts[i].seq < prompt_ckpts[oldest_pinned].seq) {
                    oldest_pinned = i;
                }
            }
        }
        if (n_pinned >= kMaxPinnedCkpts && oldest_pinned >= 0) {
            prompt_ckpts[oldest_pinned].pinned = false;
        }
    }
    if (idx < 0) {
        for (int i = 0; i < kPromptCkptCap; ++i) {
            if (!prompt_ckpts[i].valid) {
                idx = i;
                break;
            }
        }
    }
    if (idx < 0) {
        for (int i = 0; i < kPromptCkptCap; ++i) {
            if (!prompt_ckpts[i].pinned) {
                if (idx < 0 || prompt_ckpts[i].seq < prompt_ckpts[idx].seq) idx = i;
            }
        }
    }
    if (idx < 0) {
        idx = 0;
        for (int i = 1; i < kPromptCkptCap; ++i) {
            if (prompt_ckpts[i].seq < prompt_ckpts[idx].seq) idx = i;
        }
    }

    auto& ckpt = prompt_ckpts[idx];
    const size_t swa_layer_elems = static_cast<size_t>(KV_HEADS) * SWA_WIN * HEAD_DIM;
    const size_t swa_total_bytes = static_cast<size_t>(kNumSwaLayers) * 2ull * swa_layer_elems * sizeof(uint16_t);
    const size_t mtp_swa_ring_elems = static_cast<size_t>(SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM;
    const size_t mtp_swa_bytes = mtp_swa_ring_elems * sizeof(uint16_t);
    const size_t mtp_glob_ring_elems = static_cast<size_t>(kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM;
    const size_t mtp_glob_bytes = mtp_glob_ring_elems * sizeof(uint16_t);

    // Lazy pageable aligned host RAM allocation (0 pinned RAM, 0 VRAM!)
    if (!ckpt.h_swa_kv) {
        ckpt.h_swa_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(swa_total_bytes));
    }
    if (!ckpt.h_conv_state && conv_slot_bytes > 0) {
        ckpt.h_conv_state = reinterpret_cast<float*>(alloc_pageable_aligned(conv_slot_bytes));
    }
    if (cfg.enable_mtp) {
        if (!ckpt.h_mtp_swa_kv) {
            ckpt.h_mtp_swa_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(4ull * 2ull * mtp_swa_bytes));
        }
        if (shadow_kv_active && !ckpt.h_mtp_glob_kv) {
            ckpt.h_mtp_glob_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(2ull * mtp_glob_bytes));
        }
        if (!ckpt.h_mtp_newest_f) {
            ckpt.h_mtp_newest_f = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(static_cast<size_t>(H) * sizeof(uint16_t)));
        }
    }

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);

    // 1) Snapshot trailing min(P, SWA_WIN) tokens for all 40 SWA layers (D2H on compute_stream)
    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = P - lo_swa;
    const size_t host_pitch = static_cast<size_t>(SWA_WIN) * HEAD_DIM * sizeof(uint16_t);
    int swa_idx = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (dense[l].is_global) continue;
        const int ring_l = layer_swa_ring[l];
        const int r_lo = lo_swa % ring_l;
        const int n1 = std::min(n_swa, ring_l - r_lo);
        const int n2 = n_swa - n1;
        const size_t dev_pitch = static_cast<size_t>(ring_l) * HEAD_DIM * sizeof(uint16_t);
        const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
        const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
        uint16_t* hk = ckpt.h_swa_kv + static_cast<size_t>(swa_idx * 2) * swa_layer_elems;
        uint16_t* hv = ckpt.h_swa_kv + static_cast<size_t>(swa_idx * 2 + 1) * swa_layer_elems;
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(
            hk, host_pitch, d_kc[l] + static_cast<size_t>(r_lo) * HEAD_DIM, dev_pitch,
            w1, KV_HEADS, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(
            hv, host_pitch, d_vc[l] + static_cast<size_t>(r_lo) * HEAD_DIM, dev_pitch,
            w1, KV_HEADS, cudaMemcpyDeviceToHost, st));
        if (n2 > 0) {
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                hk + static_cast<size_t>(n1) * HEAD_DIM, host_pitch, d_kc[l], dev_pitch,
                w2, KV_HEADS, cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                hv + static_cast<size_t>(n1) * HEAD_DIM, host_pitch, d_vc[l], dev_pitch,
                w2, KV_HEADS, cudaMemcpyDeviceToHost, st));
        }
        ++swa_idx;
    }

    // 2) Snapshot all 48 layers x 4 sconv states (~6.19 MiB)
    if (d_conv_state_buf && conv_slot_bytes > 0) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(ckpt.h_conv_state, d_conv_state_buf, conv_slot_bytes, cudaMemcpyDeviceToHost, st));
    }

    // 3) Snapshot MTP 5L KV caches (4 SWA layers + capped L2 if ShadowKV active) & f_rnn
    if (cfg.enable_mtp) {
        int m_idx = 0;
        for (int l = 0; l < MTP_LAYERS; ++l) {
            if (l == 2) continue;
            uint16_t* hk = ckpt.h_mtp_swa_kv + static_cast<size_t>(m_idx * 2) * mtp_swa_ring_elems;
            uint16_t* hv = ckpt.h_mtp_swa_kv + static_cast<size_t>(m_idx * 2 + 1) * mtp_swa_ring_elems;
            if (d_mtp_kc[l]) INKD_CUDA_CHECK(cudaMemcpyAsync(hk, d_mtp_kc[l], mtp_swa_bytes, cudaMemcpyDeviceToHost, st));
            if (d_mtp_vc[l]) INKD_CUDA_CHECK(cudaMemcpyAsync(hv, d_mtp_vc[l], mtp_swa_bytes, cudaMemcpyDeviceToHost, st));
            ++m_idx;
        }
        if (shadow_kv_active && ckpt.h_mtp_glob_kv) {
            if (d_mtp_kc[2]) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(ckpt.h_mtp_glob_kv, d_mtp_kc[2], mtp_glob_bytes, cudaMemcpyDeviceToHost, st));
            }
            if (d_mtp_vc[2]) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(ckpt.h_mtp_glob_kv + mtp_glob_ring_elems, d_mtp_vc[2], mtp_glob_bytes, cudaMemcpyDeviceToHost, st));
            }
        }
        if (d_mtp_newest_f) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(ckpt.h_mtp_newest_f, d_mtp_newest_f, static_cast<size_t>(H) * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
        }
    }

    ckpt.pos = P;
    ckpt.mtp_pos = mtp_pos;
    for (int g = 0; g < 8; ++g) ckpt.dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];
    ckpt.tokens = tokens;
    ckpt.img_spans.clear();
    for (const auto& sp : img_spans) {
        if (static_cast<uint64_t>(sp.start_pos) + static_cast<uint64_t>(sp.num_tokens) <= static_cast<uint64_t>(P)) {
            ckpt.img_spans.push_back(sp);
        }
    }
    ckpt.seq = ++prompt_ckpt_seq;
    ckpt.pinned = reused_exact ? (ckpt.pinned || pin_boundary) : pin_boundary;
    ckpt.valid = true;
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
}

int InklingEngine::find_best_prompt_checkpoint_in_bank(
    int bank,
    const std::vector<int>& prompt,
    const std::vector<ImageSpanMeta>& img_spans
) const {
    if (num_slots != 1 || prompt.empty()) return -1;
    const PromptCheckpoint* arr = (bank == active_kv_bank || !standby_bank.allocated)
        ? prompt_ckpts : standby_bank.prompt_ckpts;
    const int cur_slot_pos = (bank == active_kv_bank || !standby_bank.allocated)
        ? slot_pos[0] : standby_bank.slot_pos0;
    int best_idx = -1;
    size_t best_len = 0;
    uint64_t best_seq = 0;
    for (int i = 0; i < kPromptCkptCap; ++i) {
        const auto& c = arr[i];
        if (!c.valid || c.pos <= 0) continue;
        if (c.pos > cur_slot_pos) continue;
        const size_t len = c.tokens.size();
        if (len != static_cast<size_t>(c.pos)) continue;
        if (len >= prompt.size()) continue;
        if (len < best_len) continue;
        if (len == best_len && best_idx >= 0 && c.seq <= best_seq) continue;
        if (std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin()) &&
            image_spans_prefix_match(len, c.img_spans, img_spans)) {
            best_idx = i;
            best_len = len;
            best_seq = c.seq;
        }
    }
    return best_idx;
}

int InklingEngine::find_best_prompt_checkpoint(
    const std::vector<int>& prompt,
    const std::vector<ImageSpanMeta>& img_spans
) const {
    return find_best_prompt_checkpoint_in_bank(active_kv_bank, prompt, img_spans);
}

void InklingEngine::restore_prompt_checkpoint(int idx) {
    if (num_slots != 1 || idx < 0 || idx >= kPromptCkptCap || !prompt_ckpts[idx].valid) {
        throw std::runtime_error("restore_prompt_checkpoint: invalid checkpoint index");
    }
    auto& ckpt = prompt_ckpts[idx];
    const int P = ckpt.pos;
    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);

    // 1) Truncate ShadowKV cleanly to [0 .. P-1] (flushing any dirty pages, invalidating pages > last_kept_page)
    if (shadow_kv_active && shadow_kv.initialized) {
        shadow_kv.truncate_to(P, st, d2h_stream);
    }

    // 2) Restore 40 SWA KV caches (H2D on compute_stream)
    const size_t swa_layer_elems = static_cast<size_t>(KV_HEADS) * SWA_WIN * HEAD_DIM;
    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = P - lo_swa;
    const size_t host_pitch = static_cast<size_t>(SWA_WIN) * HEAD_DIM * sizeof(uint16_t);
    int swa_idx = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (dense[l].is_global) continue;
        const int ring_l = layer_swa_ring[l];
        const int r_lo = lo_swa % ring_l;
        const int n1 = std::min(n_swa, ring_l - r_lo);
        const int n2 = n_swa - n1;
        const size_t dev_pitch = static_cast<size_t>(ring_l) * HEAD_DIM * sizeof(uint16_t);
        const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
        const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
        const uint16_t* hk = ckpt.h_swa_kv + static_cast<size_t>(swa_idx * 2) * swa_layer_elems;
        const uint16_t* hv = ckpt.h_swa_kv + static_cast<size_t>(swa_idx * 2 + 1) * swa_layer_elems;
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(
            d_kc[l] + static_cast<size_t>(r_lo) * HEAD_DIM, dev_pitch, hk, host_pitch,
            w1, KV_HEADS, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(
            d_vc[l] + static_cast<size_t>(r_lo) * HEAD_DIM, dev_pitch, hv, host_pitch,
            w1, KV_HEADS, cudaMemcpyHostToDevice, st));
        if (n2 > 0) {
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                d_kc[l], dev_pitch, hk + static_cast<size_t>(n1) * HEAD_DIM, host_pitch,
                w2, KV_HEADS, cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                d_vc[l], dev_pitch, hv + static_cast<size_t>(n1) * HEAD_DIM, host_pitch,
                w2, KV_HEADS, cudaMemcpyHostToDevice, st));
        }
        ++swa_idx;
    }

    // 3) Restore all 48 layers x 4 sconv states
    if (d_conv_state_buf && ckpt.h_conv_state && conv_slot_bytes > 0) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_state_buf, ckpt.h_conv_state, conv_slot_bytes, cudaMemcpyHostToDevice, st));
    }

    // 4) Restore MTP 5L KV caches & f_rnn
    if (cfg.enable_mtp) {
        const size_t mtp_swa_ring_elems = static_cast<size_t>(SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM;
        const size_t mtp_swa_bytes = mtp_swa_ring_elems * sizeof(uint16_t);
        int m_idx = 0;
        for (int l = 0; l < MTP_LAYERS; ++l) {
            if (l == 2) continue;
            const uint16_t* hk = ckpt.h_mtp_swa_kv + static_cast<size_t>(m_idx * 2) * mtp_swa_ring_elems;
            const uint16_t* hv = ckpt.h_mtp_swa_kv + static_cast<size_t>(m_idx * 2 + 1) * mtp_swa_ring_elems;
            if (d_mtp_kc[l]) INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_kc[l], hk, mtp_swa_bytes, cudaMemcpyHostToDevice, st));
            if (d_mtp_vc[l]) INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_vc[l], hv, mtp_swa_bytes, cudaMemcpyHostToDevice, st));
            ++m_idx;
        }
        if (shadow_kv_active && ckpt.h_mtp_glob_kv) {
            const size_t mtp_glob_ring_elems = static_cast<size_t>(kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM;
            const size_t mtp_glob_bytes = mtp_glob_ring_elems * sizeof(uint16_t);
            if (d_mtp_kc[2]) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_kc[2], ckpt.h_mtp_glob_kv, mtp_glob_bytes, cudaMemcpyHostToDevice, st));
            }
            if (d_mtp_vc[2]) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_vc[2], ckpt.h_mtp_glob_kv + mtp_glob_ring_elems, mtp_glob_bytes, cudaMemcpyHostToDevice, st));
            }
        }
        if (d_mtp_newest_f && ckpt.h_mtp_newest_f) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_newest_f, ckpt.h_mtp_newest_f, static_cast<size_t>(H) * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        }
        mtp_pos = ckpt.mtp_pos;
    }

    // 5) Restore position, DSA prefix block counters & suffix index; invalidate any later checkpoints (> P)
    cur_pos = P;
    slot_pos[0] = P;
    slot_last_p_loop[0] = 0.0f;
    slot_last_loop_action[0] = 0;
    for (int g = 0; g < 8; ++g) {
        slot_dsa_blks_done[0][g] = ckpt.dsa_prefix_blks_done[g];
        dsa_prefix_blks_done[g] = ckpt.dsa_prefix_blks_done[g];
    }
    if (cfg.enable_mtp && cfg.suffix_draft) {
        suffix_index.sync(ckpt.tokens);
    }
    ckpt.seq = ++prompt_ckpt_seq;
    for (int j = 0; j < kPromptCkptCap; ++j) {
        if (j != idx && prompt_ckpts[j].valid && prompt_ckpts[j].pos >= P) {
            prompt_ckpts[j].valid = false;
            prompt_ckpts[j].pinned = false;
            prompt_ckpts[j].pos = 0;
            prompt_ckpts[j].tokens.clear();
        }
    }
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
}

void InklingEngine::reset_state() {
    clear_prompt_checkpoints();
    cur_pos = 0;
    mtp_pos = 0;
    suffix_index.clear();
    for (auto& idx : slot_suffix_indices) idx.clear();
    for (auto& pol : slot_suffix_policies) pol.reset();
    for (int s = 0; s < kMaxSlotsCap; ++s) {
        slot_pos[s] = 0;
        slot_last_p_loop[s] = 0.0f;
        slot_last_loop_action[s] = 0;
        for (int g = 0; g < 8; ++g) slot_dsa_blks_done[s][g] = 0;
    }
    loop_b5_stat_t1 = 0;
    loop_b5_stat_t2 = 0;
    loop_b5_stat_p2_rows_saved = 0;
    for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = 0;
    if (d_conv_state_buf && conv_state_bytes > 0) {
        cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
        INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_state_buf, 0, conv_state_bytes, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    if (shadow_kv_active && shadow_kv.initialized) {
        cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
        shadow_kv.reset(/*keep_tokens=*/0, st);
    }
}

void InklingEngine::reset_slot(int slot) {
    if (slot < 0 || slot >= num_slots) {
        throw std::runtime_error("reset_slot: slot out of range (" + std::to_string(slot) + ")");
    }
    if (elastic_bank1_active) {
        if (!elastic_b1.slots[slot].allocated) {
            elastic_bank1_alloc_slot(slot, elastic_b1.init_ring);
        }
        elastic_b1.slots[slot].pos = 0;
        elastic_b1.slots[slot].last_p_loop = 0.0f;
        elastic_b1.slots[slot].last_loop_action = 0;
        for (int g = 0; g < 8; ++g) elastic_b1.slots[slot].dsa_blks_done[g] = 0;
        slot_pos[slot] = 0;
        slot_last_p_loop[slot] = 0.0f;
        slot_last_loop_action[slot] = 0;
        for (int g = 0; g < 8; ++g) slot_dsa_blks_done[slot][g] = 0;
        if (slot == 0) {
            cur_pos = 0;
            for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = 0;
        }
        if (d_rewind_sites) {
            dim3 grd((3 * H + 255) / 256, kNumLayers * 4, 1);
            ink_zero_conv_slot<<<grd, 256, 0, compute_stream>>>(
                reinterpret_cast<const InkRewindSite*>(d_rewind_sites), kNumLayers * 4, slot);
            INKD_CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    slot_pos[slot] = 0;
    slot_last_p_loop[slot] = 0.0f;
    slot_last_loop_action[slot] = 0;
    if (static_cast<size_t>(slot) < slot_suffix_indices.size()) {
        slot_suffix_indices[static_cast<size_t>(slot)].clear();
        slot_suffix_policies[static_cast<size_t>(slot)].reset();
    }
    for (int g = 0; g < 8; ++g) slot_dsa_blks_done[slot][g] = 0;
    if (slot == 0) {
        clear_prompt_checkpoints();
        cur_pos = 0;
        mtp_pos = 0;
        suffix_index.clear();
        for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = 0;
        if (shadow_kv_active && shadow_kv.initialized) {
            cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
            shadow_kv.reset(/*keep_tokens=*/0, st);
        }
    }
    dim3 grd((3 * H + 255) / 256, kNumLayers * 4, 1);
    ink_zero_conv_slot<<<grd, 256, 0, compute_stream>>>(
        reinterpret_cast<const InkRewindSite*>(d_rewind_sites), kNumLayers * 4, slot);
    INKD_CUDA_CHECK(cudaGetLastError());
}

void InklingEngine::fork_slot(int src_slot, int dst_slot) {
    if (src_slot < 0 || src_slot >= num_slots || dst_slot < 0 || dst_slot >= num_slots) {
        throw std::runtime_error("fork_slot: slot out of range");
    }
    if (src_slot == dst_slot) return;
    if (elastic_bank1_active) {
        if (!elastic_b1.slots[src_slot].allocated) {
            throw std::runtime_error("fork_slot: elastic src_slot not allocated");
        }
        const int P = slot_pos[src_slot];
        if (P <= 0) {
            reset_slot(dst_slot);
            return;
        }
        ensure_elastic_slot_capacity(dst_slot, std::max(elastic_b1.init_ring, P + 2));
        auto& src = elastic_b1.slots[src_slot];
        auto& dst = elastic_b1.slots[dst_slot];
        cudaStream_t st = compute_stream;

        // 1. Copy trailing min(P, SWA_WIN) tokens for all 40 local SWA layers
        const int lo_swa = std::max(0, P - SWA_WIN);
        const int n_swa = P - lo_swa;
        const int r_lo = lo_swa % SWA_RING;
        const int n1 = std::min(n_swa, SWA_RING - r_lo);
        const int n2 = n_swa - n1;
        const size_t swa_pitch = static_cast<size_t>(SWA_RING) * HEAD_DIM * sizeof(uint16_t);
        const size_t swa_w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
        const size_t swa_w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
        for (int li = 0; li < ElasticBank1Pool::kNumLocalLayers; ++li) {
            for (int kv = 0; kv < 2; ++kv) {
                const uint16_t* sptr = src.d_swa_slab + static_cast<size_t>(2 * li + kv) * swa_slot_elems;
                uint16_t*       dptr = dst.d_swa_slab + static_cast<size_t>(2 * li + kv) * swa_slot_elems;
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    dptr + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                    sptr + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                    swa_w1, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                if (n2 > 0) {
                    INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                        dptr, swa_pitch, sptr, swa_pitch, swa_w2, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                }
            }
        }

        // 2. Copy [0..P) across all 8 Global FP8 + DSA layers (handles src.ring != dst.ring cleanly!)
        const size_t src_fp8_p = static_cast<size_t>(src.ring) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
        const size_t dst_fp8_p = static_cast<size_t>(dst.ring) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
        const size_t fp8_w     = static_cast<size_t>(P) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
        const size_t src_sf_p  = static_cast<size_t>(src.ring) * sizeof(half);
        const size_t dst_sf_p  = static_cast<size_t>(dst.ring) * sizeof(half);
        const size_t sf_w      = static_cast<size_t>(P) * sizeof(half);
        const size_t src_ik_p  = static_cast<size_t>(src.ring) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t dst_ik_p  = static_cast<size_t>(dst.ring) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t ik_w      = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t src_sm_p  = static_cast<size_t>(src.dsa_max_blks) * HEAD_DIM * sizeof(float);
        const size_t dst_sm_p  = static_cast<size_t>(dst.dsa_max_blks) * HEAD_DIM * sizeof(float);
        for (int g = 0; g < 8; ++g) {
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_kc_fp8[g], dst_fp8_p, src.d_kc_fp8[g], src_fp8_p, fp8_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_vc_fp8[g], dst_fp8_p, src.d_vc_fp8[g], src_fp8_p, fp8_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_kc_sf[g],  dst_sf_p,  src.d_kc_sf[g],  src_sf_p,  sf_w,  KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_vc_sf[g],  dst_sf_p,  src.d_vc_sf[g],  src_sf_p,  sf_w,  KV_HEADS, cudaMemcpyDeviceToDevice, st));
            if (dsa_enabled) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_dsa_idx_k[g],  dst_ik_p, src.d_dsa_idx_k[g],  src_ik_p, ik_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_dsa_idx_ks[g], dst_sf_p, src.d_dsa_idx_ks[g], src_sf_p, sf_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                const int blks = slot_dsa_blks_done[src_slot][g];
                if (blks > 0) {
                    const size_t sum_w = static_cast<size_t>(blks + 1) * HEAD_DIM * sizeof(float);
                    INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_dsa_ksum[g], dst_sm_p, src.d_dsa_ksum[g], src_sm_p, sum_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpy2DAsync(dst.d_dsa_vsum[g], dst_sm_p, src.d_dsa_vsum[g], src_sm_p, sum_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                }
            }
        }
        // 3. Copy all 192 conv states
        dim3 grd((3 * H + 255) / 256, kNumLayers * 4, 1);
        ink_copy_conv_slot<<<grd, 256, 0, st>>>(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites), kNumLayers * 4, src_slot, dst_slot);
        INKD_CUDA_CHECK(cudaGetLastError());

        // 4. Mirror host slot state
        slot_pos[dst_slot] = P;
        dst.pos = P;
        slot_last_p_loop[dst_slot] = slot_last_p_loop[src_slot];
        slot_last_loop_action[dst_slot] = slot_last_loop_action[src_slot];
        dst.last_p_loop = slot_last_p_loop[dst_slot];
        dst.last_loop_action = slot_last_loop_action[dst_slot];
        for (int g = 0; g < 8; ++g) {
            slot_dsa_blks_done[dst_slot][g] = slot_dsa_blks_done[src_slot][g];
            dst.dsa_blks_done[g] = slot_dsa_blks_done[dst_slot][g];
        }
        if (dst_slot == 0) {
            cur_pos = P;
            for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];
        }
        return;
    }
    const int P = slot_pos[src_slot];
    if (P <= 0) {
        reset_slot(dst_slot);
        return;
    }
    cudaStream_t st = compute_stream;

    // 1. Copy trailing min(P, SWA_WIN) tokens in SWA ring for all 40 local layers (1 or 2 cudaMemcpy2DAsync per K/V)
    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = P - lo_swa;

    // 2. Copy [0..P-1] active prefix for all 8 global layers (FP8/BF16 KV + DSA idx_k/ksum/vsum)
    const size_t glob_bf16_pitch = static_cast<size_t>(global_ring) * HEAD_DIM * sizeof(uint16_t);
    const size_t glob_bf16_w     = static_cast<size_t>(P) * HEAD_DIM * sizeof(uint16_t);
    const size_t glob_fp8_pitch  = static_cast<size_t>(global_ring) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t glob_fp8_w      = static_cast<size_t>(P) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t glob_sf_pitch   = static_cast<size_t>(global_ring) * sizeof(half);
    const size_t glob_sf_w       = static_cast<size_t>(P) * sizeof(half);
    const size_t dsa_ik_pitch    = static_cast<size_t>(global_ring) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t dsa_ik_w        = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t dsa_sum_pitch   = static_cast<size_t>(dsa_max_blks) * HEAD_DIM * sizeof(float);

    for (int l = 0; l < kNumLayers; ++l) {
        if (!dense[l].is_global) {
            const int ring_l = layer_swa_ring[l];
            const int r_lo = lo_swa % ring_l;
            const int n1 = std::min(n_swa, ring_l - r_lo);
            const int n2 = n_swa - n1;
            const size_t swa_pitch = static_cast<size_t>(ring_l) * HEAD_DIM * sizeof(uint16_t);
            const size_t swa_w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
            const size_t swa_w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
            const size_t slot_el = layer_swa_slot_elems(l);
            const uint16_t* ksrc0 = d_kc[l] + static_cast<size_t>(src_slot) * slot_el;
            uint16_t*       kdst0 = d_kc[l] + static_cast<size_t>(dst_slot) * slot_el;
            const uint16_t* vsrc0 = d_vc[l] + static_cast<size_t>(src_slot) * slot_el;
            uint16_t*       vdst0 = d_vc[l] + static_cast<size_t>(dst_slot) * slot_el;
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                kdst0 + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                ksrc0 + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                swa_w1, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                vdst0 + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                vsrc0 + static_cast<size_t>(r_lo) * HEAD_DIM, swa_pitch,
                swa_w1, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            if (n2 > 0) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    kdst0, swa_pitch, ksrc0, swa_pitch, swa_w2, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    vdst0, swa_pitch, vsrc0, swa_pitch, swa_w2, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            }
        } else {
            const int g = l / 6;
            if (cfg.kv_fp8) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_kc_fp8[g] + static_cast<size_t>(dst_slot) * glob_slot_elems, glob_fp8_pitch,
                    d_kc_fp8[g] + static_cast<size_t>(src_slot) * glob_slot_elems, glob_fp8_pitch,
                    glob_fp8_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_vc_fp8[g] + static_cast<size_t>(dst_slot) * glob_slot_elems, glob_fp8_pitch,
                    d_vc_fp8[g] + static_cast<size_t>(src_slot) * glob_slot_elems, glob_fp8_pitch,
                    glob_fp8_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_kc_sf[g] + static_cast<size_t>(dst_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    d_kc_sf[g] + static_cast<size_t>(src_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    glob_sf_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_vc_sf[g] + static_cast<size_t>(dst_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    d_vc_sf[g] + static_cast<size_t>(src_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    glob_sf_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            } else {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_kc[l] + static_cast<size_t>(dst_slot) * glob_slot_elems, glob_bf16_pitch,
                    d_kc[l] + static_cast<size_t>(src_slot) * glob_slot_elems, glob_bf16_pitch,
                    glob_bf16_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_vc[l] + static_cast<size_t>(dst_slot) * glob_slot_elems, glob_bf16_pitch,
                    d_vc[l] + static_cast<size_t>(src_slot) * glob_slot_elems, glob_bf16_pitch,
                    glob_bf16_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
            }
            if (dsa_enabled) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_dsa_idx_k[g] + static_cast<size_t>(dst_slot) * dsa_idx_k_slot_elems, dsa_ik_pitch,
                    d_dsa_idx_k[g] + static_cast<size_t>(src_slot) * dsa_idx_k_slot_elems, dsa_ik_pitch,
                    dsa_ik_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_dsa_idx_ks[g] + static_cast<size_t>(dst_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    d_dsa_idx_ks[g] + static_cast<size_t>(src_slot) * glob_slot_sf_elems, glob_sf_pitch,
                    glob_sf_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                const int blks = slot_dsa_blks_done[src_slot][g];
                if (blks > 0) {
                    const size_t sum_w = static_cast<size_t>(blks + 1) * HEAD_DIM * sizeof(float);
                    INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                        d_dsa_ksum[g] + static_cast<size_t>(dst_slot) * dsa_slot_sum_elems, dsa_sum_pitch,
                        d_dsa_ksum[g] + static_cast<size_t>(src_slot) * dsa_slot_sum_elems, dsa_sum_pitch,
                        sum_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                        d_dsa_vsum[g] + static_cast<size_t>(dst_slot) * dsa_slot_sum_elems, dsa_sum_pitch,
                        d_dsa_vsum[g] + static_cast<size_t>(src_slot) * dsa_slot_sum_elems, dsa_sum_pitch,
                        sum_w, KV_HEADS, cudaMemcpyDeviceToDevice, st));
                }
            }
        }
    }

    // 3. Copy all 192 conv states in 1 tiny GPU kernel (<0.01 ms)
    dim3 grd((3 * H + 255) / 256, kNumLayers * 4, 1);
    ink_copy_conv_slot<<<grd, 256, 0, st>>>(
        reinterpret_cast<const InkRewindSite*>(d_rewind_sites), kNumLayers * 4, src_slot, dst_slot);
    INKD_CUDA_CHECK(cudaGetLastError());

    // 4. Mirror host slot tracking state (including B5 halt state & per-slot suffix index!)
    slot_pos[dst_slot] = P;
    slot_last_p_loop[dst_slot] = slot_last_p_loop[src_slot];
    slot_last_loop_action[dst_slot] = slot_last_loop_action[src_slot];
    if (static_cast<size_t>(dst_slot) < slot_suffix_indices.size() &&
        static_cast<size_t>(src_slot) < slot_suffix_indices.size()) {
        slot_suffix_indices[static_cast<size_t>(dst_slot)] = slot_suffix_indices[static_cast<size_t>(src_slot)];
        slot_suffix_policies[static_cast<size_t>(dst_slot)] = slot_suffix_policies[static_cast<size_t>(src_slot)];
    }
    for (int g = 0; g < 8; ++g) slot_dsa_blks_done[dst_slot][g] = slot_dsa_blks_done[src_slot][g];
    if (dst_slot == 0) {
        cur_pos = P;
        for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];
    }
}

void InklingEngine::reload_adapter(const std::string& adapter_path) {
    auto t0 = std::chrono::steady_clock::now();
    if (compute_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    if (copy_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    if (copy_stream2) INKD_CUDA_CHECK(cudaStreamSynchronize(copy_stream2));
    if (d2h_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
    if (pick_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(pick_stream));
    if (l2_prefetch_stream) INKD_CUDA_CHECK(cudaStreamSynchronize(l2_prefetch_stream));

    NativeAdapterTargets dst{};
    dst.d_output_query = d_output_query;
    for (int l = 0; l < kNumLayers; ++l) {
        dst.d_router_w[l] = dense[l].d_router_w;
        dst.d_router_bias[l] = dense[l].d_router_bias;
        dst.d_attn_q[l] = dense[l].d_attn_q;
        dst.d_mlp_q[l] = dense[l].d_mlp_q;
    }

    if (active_kv_bank != 0 && elastic_b1.enabled) {
        switch_kv_bank(0);
    }
    const bool prev_loop_active = loop_b5.active;
    const int prev_p2_rank = loop_b5.p2_rank;
    const int prev_halt_h = loop_b5.halt_h;
    const int b5_slots = std::max(num_slots, elastic_b1.enabled ? elastic_b1.max_slots : 1);
    LoraLoadStats st_load = load_adapter_safetensors(
        adapter_path, cfg.max_batch_rows, lora, adapter_base_backup, dst,
        &loop_b5, b5_slots, /*allow_loop_b5=*/!cfg.loop_b5_disabled,
        /*loop_b5_max_rows=*/b5_max_rows_cap());
    cfg.adapter_path = adapter_path;
    if (prev_loop_active != loop_b5.active || prev_p2_rank != loop_b5.p2_rank || prev_halt_h != loop_b5.halt_h) {
        for (auto& kv : layer_graph_cache) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        layer_graph_cache.clear();
    }
    reset_state();

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (adapter_path.empty()) {
        fprintf(stderr, "[inkd-lora] Reset to pristine stock weights (zero drift) in %.2fms\n", ms);
    } else {
        fprintf(stderr,
                "[inkd-lora] Loaded %s in %.2fms: rank=%d alpha=%.2f (pairs=%d, router_w=%d, router_b=%d, attn_q=%d, mlp_q=%d, out_q=%d, loop_b5=%d p2_r=%d halt_h=%d rows_cap=%d)\n",
                adapter_path.c_str(), ms, st_load.rank, st_load.alpha, st_load.n_lora_pairs,
                st_load.n_router_w, st_load.n_router_bias, st_load.n_attn_q, st_load.n_mlp_q,
                st_load.has_output_query ? 1 : 0,
                st_load.has_loop_b5 ? 1 : 0, st_load.loop_b5_p2_rank, st_load.loop_b5_halt_h, loop_b5.rows_cap);
    }
}

void InklingEngine::init(const EngineConfig& config) {
    cfg = config;
    INKD_CUDA_CHECK(cudaSetDevice(0));
    INKD_CUBLAS_CHECK(cublasCreate(&cublas));
    INKD_CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
    // Bind one shared 32 MiB cuBLAS/cuBLASLt workspace BEFORE any GEMM so cuBLAS never allocates secret 32-64 MiB lazy workspaces!
    constexpr size_t kCublasWsBytes = 32ull << 20;
    INKD_CUDA_CHECK(cudaMalloc(&d_cublas_ws, kCublasWsBytes));
    INKD_CUBLAS_CHECK(cublasSetWorkspace(cublas, d_cublas_ws, kCublasWsBytes));
    d_lt_ws = d_cublas_ws;
    int least_prio = 0, high_prio = 0;
    INKD_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &high_prio));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream2, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithPriority(&pick_stream, cudaStreamNonBlocking, high_prio));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&l2_prefetch_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&l2_fork_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&l2_join_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&final_done_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&embed_h2d_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&pick_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&pick_d2h_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_start_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_d2h_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&stage_gu_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&down_done_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&down_done_ev_alt, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_evict_ev, cudaEventDisableTiming));
    for (int w = 0; w < kMaxPrefillWaves; ++w) {
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&wave_ready_ev[w], cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&wave_aux_ev[w], cudaEventDisableTiming));
    }
    for (int s = 0; s < 2; ++s) {
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&wave_done_ev[s], cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventRecord(wave_done_ev[s], compute_stream));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&promo_done_ev[s], cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventRecord(promo_done_ev[s], d2h_stream));
    }
    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, compute_stream));
    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev_alt, compute_stream));
    if (cfg.event_profile && !ev_prof_init) {
        INKD_CUDA_CHECK(cudaEventCreate(&ev_step_e0));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_step_e1));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_step_u0));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_step_u1));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_mtp_a0));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_mtp_a1));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_mtp_d0));
        INKD_CUDA_CHECK(cudaEventCreate(&ev_mtp_d1));
        for (int l = 0; l < kNumLayers; ++l) {
            for (int k = 0; k < 10; ++k) {
                INKD_CUDA_CHECK(cudaEventCreate(&ev_l[l][k]));
            }
        }
        ev_prof_init = true;
    }

    load_dense_weights();
    setup_l2_prefetch();
    if (cfg.enable_mtp) load_mtp_weights();
    load_dsa_weights();
    load_shared_experts();
    load_steer_vectors();
    alloc_workspace();
    if (!cfg.adapter_path.empty()) {
        reload_adapter(cfg.adapter_path);
    }
    if (cfg.loop_b5 && !cfg.loop_b5_disabled && !loop_b5.allocated) {
        const int b5_slots = std::max(num_slots, elastic_b1.enabled ? elastic_b1.max_slots : 1);
        loop_b5.ensure_allocated(cfg.max_batch_rows, b5_slots, b5_max_rows_cap());
    }
    prewarm_cublas();

    // Check actual free VRAM left before loading EXL3 expert cache; expert_store.load() solves exact
    // (vram_used + 2-wave stage_buf + suh/svh/tp) fixed-point leaving cfg.vram_headroom_gib safety headroom!
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double free_gib = free_b / double(1ull << 30);
    if (cfg.vram_expert_gib <= 0.0) {
        fprintf(stderr, "[inkd-init] Free VRAM before experts: %.2f GiB -> auto-packing EXL3 experts (%.2f GiB safety headroom)\n",
                free_gib, cfg.vram_headroom_gib);
    } else {
        fprintf(stderr, "[inkd-init] Free VRAM before experts: %.2f GiB -> requesting up to %.2f GiB EXL3 experts (%.2f GiB safety headroom)\n",
                free_gib, cfg.vram_expert_gib, cfg.vram_headroom_gib);
    }
    const bool pin_loop_b5 = (cfg.loop_b5 || loop_b5.active) && !cfg.loop_b5_disabled;
    expert_store.load(cfg.model_dir, cfg.vram_expert_gib, cfg.hot_map_path, /*stage_mib=*/256,
                      cfg.load_threads, cfg.max_batch_rows, cfg.pinned_ram_gib,
                      cfg.vram_headroom_gib, cfg.ram_expert_gib, cfg.enable_dyn_cache,
                      pin_loop_b5, cfg.loop_b5_pin_mode);

    // Ensure all stream-0 init uploads (dense, MTP, DSA, L2 ranges, expert tables) are visible on non-blocking streams!
    INKD_CUDA_CHECK(cudaDeviceSynchronize());

    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr, "[inkd-init] READY! Final free VRAM: %.2f / %.2f GiB\n",
            free_b / double(1ull << 30), total_b / double(1ull << 30));
}

void InklingEngine::forward_chunk(
    const int* host_tokens,
    int rows,
    bool all_logits,
    bool capture_taps,
    std::vector<int>& out_greedy,
    float* out_logits_last,
    bool capture_conv_hist,
    bool allow_h1,
    float* out_logits_all
) {
    int seg_slot = 0;
    int seg_p0 = cur_pos;
    int seg_nr = rows;
    forward_chunk_impl(
        host_tokens, rows, /*n_batch_segs=*/1,
        &seg_slot, &seg_p0, &seg_nr,
        all_logits, capture_taps, /*gpu_sample=*/false, nullptr,
        out_greedy, nullptr, out_logits_last, capture_conv_hist,
        /*n_sample_rows=*/0, /*sample_row_indices=*/nullptr, /*skip_logits=*/false,
        allow_h1, out_logits_all);
}

void InklingEngine::forward_chunk_impl(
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
    std::vector<int>& out_greedy,
    std::vector<float>* out_logprobs,
    float* out_logits_last,
    bool capture_conv_hist,
    int n_sample_rows,
    const int* sample_row_indices,
    bool skip_logits,
    bool allow_h1,
    float* out_logits_all,
    const int* mtp_verify_drafts,
    MtpVerifyRowOut* out_mtp_verify,
    bool mtp_verify_use_q,
    bool skip_l47_tail,
    int super_sub_chunk,
    const uint8_t* seg_is_decode,
    const uint64_t* seg_seeds,
    BatchVerifyRowOut* out_batch_verify
) {
    const bool do_layer_major = (super_sub_chunk > 0 && rows > super_sub_chunk && n_batch_segs == 1 &&
                                 seg_slots[0] == 0 && !capture_taps && !all_logits && !gpu_sample &&
                                 !capture_conv_hist && n_sample_rows == 0 && mtp_verify_drafts == nullptr &&
                                 !dsa_dump.active && !shared_dump.active && !loop_probe.active && pending_img_spans.empty());
    const int lm_G = rows;
    const int lm_sub_R = do_layer_major ? super_sub_chunk : rows;
    const int lm_base_pos = seg_pos0[0];
    int lm_pos0_buf = lm_base_pos;
    int lm_nrows_buf = std::min(lm_sub_R, lm_G);
    if (do_layer_major) {
        if (lm_sub_R <= 0 || lm_sub_R > cfg.max_batch_rows) throw std::runtime_error("Invalid super_sub_chunk in forward_chunk");
        if (lm_G > 8 * cfg.max_batch_rows) throw std::runtime_error("Layer-Major super-chunk exceeds d_blocks capacity (8*chunk)");
        if (loop_b5.active && lm_sub_R > loop_b5.rows_cap) throw std::runtime_error("super_sub_chunk exceeds LoopB5State::rows_cap");
        if (loop_b5.active && lm_sub_R + SWA_WIN - 1 > layer_swa_ring[LoopB5State::kLStart]) {
            throw std::runtime_error("super_sub_chunk exceeds wrap-free B5 SWA ring");
        }
        seg_pos0 = &lm_pos0_buf;
        seg_nrows = &lm_nrows_buf;
        rows = lm_nrows_buf;
    } else {
        if (rows <= 0 || rows > cfg.max_batch_rows) throw std::runtime_error("Invalid rows in forward_chunk");
        if (loop_b5.active && rows > loop_b5.rows_cap) {
            throw std::runtime_error("forward_chunk rows=" + std::to_string(rows) +
                                     " exceeds LoopB5State::rows_cap=" + std::to_string(loop_b5.rows_cap));
        }
        const int eff_b5_swa_ring = elastic_bank1_active ? SWA_RING : layer_swa_ring[LoopB5State::kLStart];
        if (loop_b5.active && rows + SWA_WIN - 1 > eff_b5_swa_ring) {
            throw std::runtime_error("forward_chunk rows=" + std::to_string(rows) +
                                     " exceeds wrap-free B5 SWA ring=" + std::to_string(eff_b5_swa_ring));
        }
    }
    if (n_batch_segs <= 0 || n_batch_segs > kMaxSlotsCap) throw std::runtime_error("Invalid n_batch_segs");
    if (capture_conv_hist && rows > conv_hist_cap_rows) {
        throw std::runtime_error("capture_conv_hist rows=" + std::to_string(rows) +
                                 " exceeds conv_hist_cap_rows=" + std::to_string(conv_hist_cap_rows));
    }
    if (capture_conv_hist && !d_conv_hist_buf) throw std::runtime_error("capture_conv_hist requires conv_hist buffer");
    if (capture_taps && !d_taps) throw std::runtime_error("capture_taps requires cfg.enable_mtp=true during init");
    const bool skip_l47_tail_eff = skip_l47_tail && skip_logits && !capture_taps && !all_logits && !dsa_dump.active && !shared_dump.active && !loop_probe.active && (rows > MTP_BLOCK);
    const bool mtp_ring_capped_fwd = shadow_kv_active || (active_kv_bank == 1);
    const int eff_tap_cap = (d_taps_g2_f32 != nullptr)
        ? (mtp_ring_capped_fwd ? cfg.max_batch_rows : (mtp_tap_cap + mtp_g2_cap))
        : mtp_tap_cap;
    if (capture_taps && rows > eff_tap_cap) {
        throw std::runtime_error("capture_taps rows=" + std::to_string(rows) +
                                 " exceeds eff_tap_cap=" + std::to_string(eff_tap_cap));
    }
    auto t_tot0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;

    const bool multi_slot = (n_batch_segs > 1) || (seg_slots[0] != 0);

    // 1. Gather host-pinned embeddings for `rows` tokens + per-segment metadata -> true async H2D!
    InkSeg* segs_h = reinterpret_cast<InkSeg*>(h_seg_pin);
    InkSeg* gsegs_h = reinterpret_cast<InkSeg*>(h_global_segs_pin);
    int n_tiles = 0;
    int max_seg_rows = 0;
    int max_pos_hi = 0;
    int max_swa_grid_z = 1;
    struct SwaMicroTile {
        int m0;
        int mc;
        int seg_idx;
        int slot_id = 0;
    };
    std::vector<SwaMicroTile> swa_tiles;
    int n_swa_segs = n_batch_segs;
    const bool do_ev_prof = cfg.event_profile && ev_prof_init && !do_layer_major && (rows <= MTP_BLOCK) && !loop_probe.active;
    if (embed_h2d_pending) {
        INKD_CUDA_CHECK(cudaEventSynchronize(embed_h2d_ev));
        embed_h2d_pending = false;
    }
    if (!do_layer_major) {
    int row_cursor = 0;
    for (int s = 0; s < n_batch_segs; ++s) {
        const int sl = seg_slots[s];
        const int p0 = seg_pos0[s];
        const int nr = seg_nrows[s];
        max_seg_rows = std::max(max_seg_rows, nr);
        const int p_hi = p0 + nr - 1;
        max_pos_hi = std::max(max_pos_hi, p_hi);
        const int tile_lo = std::max(0, p0 - SWA_WIN + 1);
        max_swa_grid_z = std::max(max_swa_grid_z, (p_hi / 256) - (tile_lo / 256) + 1);

        segs_h[s]  = InkSeg{row_cursor, nr, p0, 0, elastic_bank1_active ? 0ll : (static_cast<long long>(sl) * static_cast<long long>(swa_slot_elems))};
        gsegs_h[s] = InkSeg{row_cursor, nr, p0, 0, elastic_bank1_active ? 0ll : (static_cast<long long>(sl) * static_cast<long long>(glob_slot_elems))};
        h_conv_segs_pin[s] = make_int4(row_cursor, nr, sl, p0);

        for (int r = 0; r < nr; ++r) {
            const int grow = row_cursor + r;
            const int tid = host_tokens[grow];
            if (tid < 0 || tid >= VOCAB) throw std::runtime_error("Token ID out of range");
            h_rpos_pin[grow] = p0 + r;
            h_rseg_pin[grow] = s;
            h_rslot_pin[grow] = sl;
        }
        const int seg_tiles = (nr * (Q_HEADS / KV_HEADS) + 63) / 64;
        for (int t = 0; t < seg_tiles; ++t) {
            h_tiles_pin[n_tiles++] = make_int2(s, t * 64);
        }
        row_cursor += nr;
    }
    // Parallel mmap->pinned embedding gather when rows >= 512 (cuts 72ms single-thread page-fault gather -> ~10ms!)
    if (rows >= 512) {
        const int nt = std::min(8, rows / 256);
        std::vector<std::thread> eth;
        eth.reserve(static_cast<size_t>(nt));
        for (int ti = 0; ti < nt; ++ti) {
            const int r0 = (rows * ti) / nt;
            const int r1 = (rows * (ti + 1)) / nt;
            eth.emplace_back([this, host_tokens, r0, r1]() {
                for (int grow = r0; grow < r1; ++grow) {
                    const int tid = host_tokens[grow];
                    std::memcpy(h_emb_pin + static_cast<size_t>(grow) * H,
                                h_embed + static_cast<size_t>(tid) * H, H * sizeof(uint16_t));
                }
            });
        }
        for (auto& t : eth) t.join();
    } else {
        for (int grow = 0; grow < rows; ++grow) {
            const int tid = host_tokens[grow];
            std::memcpy(h_emb_pin + static_cast<size_t>(grow) * H,
                        h_embed + static_cast<size_t>(tid) * H, H * sizeof(uint16_t));
        }
    }

    if (max_seg_rows > SWA_WIN) {
        swa_tiles.reserve(static_cast<size_t>(n_batch_segs) + static_cast<size_t>(rows / SWA_WIN) + 2);
        for (int s = 0; s < n_batch_segs; ++s) {
            const int r0 = segs_h[s].row0;
            const int nr = seg_nrows[s];
            const int p0 = seg_pos0[s];
            const int sl = seg_slots[s];
            const long long sl_off = segs_h[s].off;
            if (nr <= SWA_WIN) {
                swa_tiles.push_back(SwaMicroTile{r0, nr, s, sl});
            } else {
                for (int lm0 = 0; lm0 < nr; lm0 += SWA_WIN) {
                    const int mc = std::min(SWA_WIN, nr - lm0);
                    const int tidx = n_swa_segs++;
                    segs_h[tidx] = InkSeg{r0 + lm0, mc, p0 + lm0, 0, sl_off};
                    swa_tiles.push_back(SwaMicroTile{r0 + lm0, mc, tidx, sl});
                }
            }
        }
    }


    if (do_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_step_e0, st));
    if (rows <= MTP_BLOCK) l2_prefetch_front_begin(0, st);
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_embed_gather, h_emb_pin, static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_p, rows, H, 1e-6f, st);
    // Multimodal vision splice: replace post-embed_norm hidden states `d_p` at overlapping image spans
    // (matches upstream `Inkling2Model.forward`: `inputs_embeds = embed_norm(embed(ids)); masked_scatter(img_embeds)`).
    // Zero overhead when text-only (`pending_img_spans.empty()`) and zero persistent GPU VRAM!
    if (!pending_img_spans.empty()) {
        int seg_row0 = 0;
        for (int s = 0; s < n_batch_segs; ++s) {
            const int sl = seg_slots[s];
            const int nr = seg_nrows[s];
            if (sl == pending_img_slot) {
                const int64_t p0 = static_cast<int64_t>(seg_pos0[s]);
                const int64_t p1 = p0 + static_cast<int64_t>(nr);
                for (const auto& sp : pending_img_spans) {
                    const int64_t sp0 = static_cast<int64_t>(sp.meta.start_pos);
                    const int64_t sp1 = sp0 + static_cast<int64_t>(sp.meta.num_tokens);
                    const int64_t ov0 = std::max(p0, sp0);
                    const int64_t ov1 = std::min(p1, sp1);
                    if (ov0 < ov1) {
                        const size_t n_ov = static_cast<size_t>(ov1 - ov0);
                        const size_t dst_row = static_cast<size_t>(seg_row0) + static_cast<size_t>(ov0 - p0);
                        const size_t src_row = static_cast<size_t>(ov0 - sp0);
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_p + dst_row * static_cast<size_t>(H),
                            sp.bf16_embeds.data() + src_row * static_cast<size_t>(H),
                            n_ov * static_cast<size_t>(H) * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, st));
                    }
                }
            }
            seg_row0 += nr;
        }
    }
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rpos, h_rpos_pin, static_cast<size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rseg, h_rseg_pin, static_cast<size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rslot, h_rslot_pin, static_cast<size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, h_seg_pin, static_cast<size_t>(n_swa_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_global_segs, h_global_segs_pin, static_cast<size_t>(n_batch_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_segs, h_conv_segs_pin, static_cast<size_t>(n_batch_segs) * sizeof(int4), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_tiles, h_tiles_pin, static_cast<size_t>(n_tiles) * sizeof(int2), cudaMemcpyHostToDevice, st));
    if (rows > MTP_BLOCK && embed_h2d_ev) {
        INKD_CUDA_CHECK(cudaEventRecord(embed_h2d_ev, st));
        embed_h2d_pending = true;
    }
    if (rows <= MTP_BLOCK) l2_prefetch_end(0, true, st);
    if (do_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_step_e1, st));
    } // end if (!do_layer_major)

    bool wide_mix = (rows > 8);
    // ds41d Ch. 47 (H1): exact stopping-time mid-forward MTP verify-row cutoff (B=1 MTP verify rows>1 ONLY;
    // NEVER active during prefill or B>1 multi-slot GEN_BATCH!).
    const bool do_h1 = allow_h1 && cfg.h1_enable && !multi_slot && (n_batch_segs == 1) &&
                       (rows > 1) && (rows <= MTP_BLOCK) && !loop_probe.active && !dsa_dump.active;
    h1_state.active = do_h1;
    h1_state.cuts = 0;
    h1_state.rows_saved = 0;
    h1_state.spent.fill(0.0);
    if (do_h1) {
        h1_state.cfg.enable = true;
        h1_state.cfg.theta = cfg.h1_theta;
        h1_state.cfg.accept = cfg.h1_accept;
        h1_state.cfg.tok_ms = cfg.h1_tok_ms;
        h1_state.cfg.ram_ms = cfg.h1_ram_ms;
        expert_store.snapshot_vram_residency(h1_state.snap);
    }

    auto tap_channel = [](int l) -> int {
        switch (l) {
            case 5: return 0; case 11: return 1; case 17: return 2; case 23: return 3;
            case 29: return 4; case 35: return 5; case 41: return 6; default: return -1;
        }
    };
    auto emit_tap_capture = [&](int ch, const uint16_t* src_ptr, int src_row_base) {
        if (rows <= mtp_tap_cap) {
            const size_t tot = static_cast<size_t>(rows) * H;
            ink_capture_tap<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, st>>>(
                src_ptr, d_taps, rows, H, ch, 8);
        } else {
            const int n_tail = mtp_tap_cap;
            const int tail_row0 = rows - n_tail;
            const int keep_g2 = std::min(rows, mtp_tap_cap + mtp_g2_cap);
            const int g2_row0 = rows - keep_g2;
            const int n_g2_hi = keep_g2 - n_tail;
            if (n_g2_hi > 0 && d_taps_g2_f32 && mtp.d_fuse_alpha) {
                const size_t g2_tot = static_cast<size_t>(n_g2_hi) * H;
                ink_accum_tap_g2_f32<<<static_cast<unsigned int>((g2_tot + 255) / 256), 256, 0, st>>>(
                    src_ptr + static_cast<size_t>(g2_row0 - src_row_base) * H,
                    mtp.d_fuse_alpha + 2 * 8 + ch, d_taps_g2_f32, n_g2_hi, H, ch == 0);
            }
            const size_t tail_tot = static_cast<size_t>(n_tail) * H;
            ink_capture_tap<<<static_cast<unsigned int>((tail_tot + 255) / 256), 256, 0, st>>>(
                src_ptr + static_cast<size_t>(tail_row0 - src_row_base) * H,
                d_taps, n_tail, H, ch, 8);
        }
    };

    const bool use_block_prenorm = !loop_probe.active;
    auto run_mix_fast = [&](const InkMixArgs& ma, bool wide, int rrs_row_off = 0, cudaStream_t mix_st = nullptr, bool emit_mxfp8_q0 = false) -> bool {
        cudaStream_t s_use = mix_st ? mix_st : st;
        const bool can_emit = emit_mxfp8_q0 && (ma.C == 4608) && (ma.nq == 1 || ma.nq == 3) && (d_x_fp8 != nullptr) && (d_x_mxfp8_s != nullptr);
        const int Mpad = (ma.rows + 127) & ~127;
        if (ma.C == 4608 && ma.nq == 1) {
            if (can_emit) {
                if (use_block_prenorm && ma.query != nullptr) {
                    if (ma.n_blocks <= 4) {
                        ink_mix_fast<1, true, 4, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    } else if (ma.rows <= 512) {
                        ink_mix_fast<1, true, 8, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    } else {
                        ink_mix_fast_hiocc<1, true, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    }
                } else {
                    ink_mix_fast<1, false, 8, true><<<Mpad, 576, 0, s_use>>>(ma, nullptr, 0, d_x_fp8, d_x_mxfp8_s);
                }
                return true;
            }
            if (use_block_prenorm && ma.query != nullptr) {
                if (ma.n_blocks <= 4) {
                    ink_launch_pdl(ink_env_pdl_enabled() && ma.rows <= MTP_BLOCK, dim3(ma.rows), dim3(576), 0, s_use, ink_mix_fast<1, true, 4, false>, ma, (const float*)(d_block_rrs + rrs_row_off), cfg.max_batch_rows, (__nv_fp8_e4m3*)nullptr, (uint8_t*)nullptr);
                } else if (ma.rows <= 512) {
                    ink_launch_pdl(ink_env_pdl_enabled() && ma.rows <= MTP_BLOCK, dim3(ma.rows), dim3(576), 0, s_use, ink_mix_fast<1, true, 8, false>, ma, (const float*)(d_block_rrs + rrs_row_off), cfg.max_batch_rows, (__nv_fp8_e4m3*)nullptr, (uint8_t*)nullptr);
                } else {
                    ink_mix_fast_hiocc<1, true, false><<<ma.rows, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows);
                }
            } else {
                ink_mix_fast<1, false, 8, false><<<ma.rows, 576, 0, s_use>>>(ma);
            }
            return false;
        } else if (ma.C == 4608 && ma.nq == 3) {
            if (can_emit) {
                if (use_block_prenorm && ma.query != nullptr) {
                    if (ma.n_blocks <= 4) {
                        ink_mix_fast<3, true, 4, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    } else if (ma.rows <= 512) {
                        ink_mix_fast<3, true, 8, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    } else {
                        ink_mix_fast_hiocc<3, true, true><<<Mpad, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows, d_x_fp8, d_x_mxfp8_s);
                    }
                } else {
                    ink_mix_fast<3, false, 8, true><<<Mpad, 576, 0, s_use>>>(ma, nullptr, 0, d_x_fp8, d_x_mxfp8_s);
                }
                return true;
            }
            if (use_block_prenorm && ma.query != nullptr) {
                if (ma.n_blocks <= 4) {
                    ink_launch_pdl(ink_env_pdl_enabled() && ma.rows <= MTP_BLOCK, dim3(ma.rows), dim3(576), 0, s_use, ink_mix_fast<3, true, 4, false>, ma, (const float*)(d_block_rrs + rrs_row_off), cfg.max_batch_rows, (__nv_fp8_e4m3*)nullptr, (uint8_t*)nullptr);
                } else if (ma.rows <= 512) {
                    ink_launch_pdl(ink_env_pdl_enabled() && ma.rows <= MTP_BLOCK, dim3(ma.rows), dim3(576), 0, s_use, ink_mix_fast<3, true, 8, false>, ma, (const float*)(d_block_rrs + rrs_row_off), cfg.max_batch_rows, (__nv_fp8_e4m3*)nullptr, (uint8_t*)nullptr);
                } else {
                    ink_mix_fast_hiocc<3, true, false><<<ma.rows, 576, 0, s_use>>>(ma, d_block_rrs + rrs_row_off, cfg.max_batch_rows);
                }
            } else {
                ink_mix_fast<3, false, 8, false><<<ma.rows, 576, 0, s_use>>>(ma);
            }
            return false;
        } else {
            launch_ink2_mix(ma, wide, s_use, use_block_prenorm && (ma.query != nullptr),
                            use_block_prenorm ? (d_block_rrs + rrs_row_off) : nullptr, cfg.max_batch_rows);
            return false;
        }
    };

    static const bool env_pf_interleave = []() {
        const char* s = std::getenv("INKD_PF_INTERLEAVE");
        return !(s && *s && std::atoi(s) == 0);
    }();
    static const bool env_b5_async_p1 = []() {
        const char* s = std::getenv("INKD_B5_ASYNC_P1");
        return !(s && *s && std::atoi(s) == 0);
    }();
    static const bool env_la_overlap = []() {
        const char* s = std::getenv("INKD_LA_OVERLAP");
        return (s && *s && std::atoi(s) != 0);
    }();
    auto slice_prefill_wave = [](const PrefillWave& vw, int s, int n_slices) -> PrefillWave {
        PrefillWave out{};
        auto sr = [&](int base_off, int total_cnt, int& out_off, int& out_cnt) {
            const int b = (s * total_cnt) / n_slices;
            const int e = ((s + 1) * total_cnt) / n_slices;
            out_off = base_off + b;
            out_cnt = e - b;
        };
        sr(vw.off16, vw.cnt16, out.off16, out.cnt16);
        sr(vw.off32, vw.cnt32, out.off32, out.cnt32);
        sr(vw.off64, vw.cnt64, out.off64, out.cnt64);
        out.item_cnt = out.cnt16 + out.cnt32 + out.cnt64;
        return out;
    };

    auto tic = [&]() {
        if (cfg.profile) cudaStreamSynchronize(st);
        return std::chrono::steady_clock::now();
    };
    auto add_ms = [&](double& dst, std::chrono::steady_clock::time_point t0) {
        if (cfg.profile) {
            cudaStreamSynchronize(st);
            dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    };

    // 2. Run all 48 layers (with optional zero-shot T=2 loop probe or native StepFun --loop-b5 hook!)
    bool b5_p2_sparse = false;
    auto run_one_layer = [&](int l, bool is_b5_pass2 = false, bool lm_front_only = false) {
        const auto& ly = dense[l];
        const bool skip_l47_now = skip_l47_tail_eff && !is_b5_pass2 && (l == kNumLayers - 1);
        const bool in_b5_block = (l >= LoopB5State::kLStart && l <= LoopB5State::kLEnd);
        const bool b5_p1_snap = loop_b5.active && in_b5_block && !is_b5_pass2;
        const int b5_li = l - LoopB5State::kLStart;
        const bool layer_ev_prof = do_ev_prof && !is_b5_pass2;
        const int k_eff = shared_experts.active ? shared_experts.k_eff : kTopK;
        const float r_scale = shared_experts.active ? shared_experts.routed_scale[l] : 8.0f;
        int P = rows * k_eff;
        const bool do_lookahead = !is_b5_pass2 && (cfg.lookahead_max > 0) && (rows <= MTP_BLOCK) && (l >= cfg.lookahead_min_layer) && (l >= 1);
        const int pos_hi_g = max_pos_hi;
        bool dsa_need_prefix = false;
        if (ly.is_global && dsa_enabled && !is_b5_pass2) {
            const int g = l / 6;
            for (int s = 0; s < n_batch_segs; ++s) {
                const int sl = seg_slots[s];
                const int cur_seg_nr = (n_batch_segs == 1) ? rows : seg_nrows[s];
                const int s_hi = seg_pos0[s] + cur_seg_nr - 1;
                const int wb = std::max(0, (s_hi - 32) / kDsaPrefixBlk);
                if (wb > slot_dsa_blks_done[sl][g]) {
                    dsa_need_prefix = true;
                    break;
                }
            }
        }
        const bool shadow_hoist_write = ly.is_global && shadow_kv_active && !is_b5_pass2 && cfg.kv_fp8 && (rows <= 16);
        if (shadow_hoist_write) {
            shadow_kv.prepare_write_pages(l / 6, seg_pos0[0], seg_pos0[0] + rows - 1, st, d2h_stream, /*flush_partial=*/false);
        }
        const bool is_graph_shape = (rows <= MTP_BLOCK) && ((n_batch_segs == 1) || (max_seg_rows == 1));
        const bool use_graph = cfg.enable_graphs && !cfg.profile && !dsa_dump.active && !shared_dump.active && !dsa_need_prefix && !loop_probe.active && is_graph_shape;
        const int dyn_z_g = ly.is_global ? (dsa_enabled ? ((pos_hi_g / 4096) + 1) : ((pos_hi_g / 1024) + 1)) : (elastic_bank1_active ? 1 : max_swa_grid_z);

        // Step A: Pre-attention Speculative Lookahead Predictor (100% CUDA-Graph compatible, zero compute_stream stall!):
        // When INKD_LA_OVERLAP=1, runs on high-priority `pick_stream` concurrently with `2a..2d` (which reads d_p/d_blocks
        // read-only!), using fast TC Split-K router `ink_router_tc_sk_m8<8, 4>` for rows=5..8!
        if (do_lookahead) {
            if (!d_la_normed) ensure_lookahead_buffers();
            cudaStream_t la_st = env_la_overlap ? pick_stream : st;
            if (env_la_overlap) {
                INKD_CUDA_CHECK(cudaEventRecord(la_start_ev, st));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, la_start_ev, 0));
            }
            InkMixArgs lma{};
            for (int b = 0; b < ly.blocks_in; ++b) lma.blocks[b] = d_blocks + static_cast<size_t>(b) * cfg.max_batch_rows * H;
            lma.partial = d_p;
            lma.partial_bf16 = 1;
            lma.query = ly.d_mlp_q;
            lma.n_blocks = ly.blocks_in;
            lma.nq = 1;
            lma.norm[0] = ly.d_mlp_norm;
            lma.out = d_la_normed;
            lma.rows = rows;
            lma.C = H;
            lma.eps = 1e-6f;
            run_mix_fast(lma, false, 0, la_st);
            if (rows <= 4) {
                launch_ink_rowdot_fast(d_la_normed, ly.d_router_w, d_la_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, la_st);
                if (k_eff == 6) ink_topk_fast<false, 6><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
                else            ink_topk_fast<false, 8><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
            } else if (rows <= 8) {
                ink_router_tc_sk_m8<8, 4><<<dim3(kNumExperts / 16, 8, 1), 128, 0, la_st>>>(d_la_normed, ly.d_router_w, d_la_scores, rows, kNumExperts, H);
                if (k_eff == 6) ink_topk_reduce_sk_fast<8, 6><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
                else            ink_topk_reduce_sk_fast<8, 8><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
            } else {
                launch_ink2_rowdot(d_la_normed, ly.d_router_w, d_la_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, la_st);
                if (k_eff == 6) ink_topk_fast<false, 6><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
                else            ink_topk_fast<false, 8><<<(rows + 7) / 8, 256, 0, la_st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, r_scale);
            }
            if (!env_la_overlap) {
                INKD_CUDA_CHECK(cudaEventRecord(la_ready_ev, st));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, la_ready_ev, 0));
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_la_pick_pin, d_la_pick, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, pick_stream));
            INKD_CUDA_CHECK(cudaEventRecord(la_d2h_ev, pick_stream));
        }

        auto run_layer_front = [&]() {
        if (steer_loaded && !is_b5_pass2) {
            ink_steer_dp_bf16_kernel<<<rows, 256, 0, st>>>(
                d_p,
                d_steer_vecs + static_cast<size_t>(l) * H,
                d_steer_scales + l,
                d_steer_mode,
                rows,
                H
            );
        }
        if (capture_taps && !is_b5_pass2) {
            int ch = tap_channel(l);
            if (ch >= 0) {
                emit_tap_capture(ch, d_p, 0);
            }
        }

        // 2a. Pre-attention AttnRes + RMSNorm (Q branch ONLY on Global L35 Pass 2!)
        auto ts = tic();
        InkMixArgs ma{};
        for (int b = 0; b < ly.blocks_in; ++b) ma.blocks[b] = d_blocks + static_cast<size_t>(b) * cfg.max_batch_rows * H;
        ma.partial = d_p;
        ma.partial_bf16 = 1;
        ma.query = ly.d_attn_q;  // nullptr for layer 0!
        ma.n_blocks = ly.blocks_in;
        ma.rows = rows;
        ma.C = H;
        ma.eps = 1e-6f;
        if (ly.is_global && !is_b5_pass2) {
            ma.nq = 3;
            ma.norm[0] = ly.d_q_norm;
            ma.norm[1] = ly.d_k_norm;
            ma.norm[2] = ly.d_v_norm;
        } else {
            ma.nq = 1;
            ma.norm[0] = ly.is_global ? ly.d_q_norm : ly.d_attn_norm;
        }
        ma.out = d_ar_out;
        const bool mxfp8_fast_pf_pre = (ly.w_fused.fmt == DenseFormat::MXFP8) && (rows >= 16) && !skip_l47_now;
        const bool q0_mxfp8_fused = run_mix_fast(ma, wide_mix, 0, nullptr, mxfp8_fast_pf_pre);
        add_ms(prof.sconv_ar_ms, ts);

        const uint16_t* q_in = d_ar_out;
        const uint16_t* k_in = (ly.is_global && !is_b5_pass2) ? (d_ar_out + static_cast<size_t>(rows) * H) : d_ar_out;
        const uint16_t* v_in = (ly.is_global && !is_b5_pass2) ? (d_ar_out + static_cast<size_t>(2) * rows * H) : d_ar_out;

        // 2b. Fused attention projections (FP8 decode: fused direct scatter -> kills 48 split launches + DRAM roundtrips!
        //     FP8 prefill: native Blackwell 624 TFLOPS cublasLt FP8 + fused scale/split -> kills dequant + extra pass!)
        auto td = tic();
        uint16_t* q_ptr = d_q_raw;
        uint16_t* k_ptr = d_k_raw;
        uint16_t* v_ptr = d_v_raw;
        uint16_t* r_ptr = d_rel_raw;
        uint16_t* g_ptr = d_gate;
        const bool fp8_fast_dec   = (ly.w_fused.fmt == DenseFormat::FP8) && (rows >= 2) && (rows <= 8);
        const bool fp8_fast_pf    = (ly.w_fused.fmt == DenseFormat::FP8) && (rows >= 64) && ((rows % 16) == 0);
        const bool mxfp8_fast_dec = (ly.w_fused.fmt == DenseFormat::MXFP8) && (rows >= 1) && (rows <= 8);
        const bool mxfp8_fast_pf  = (ly.w_fused.fmt == DenseFormat::MXFP8) && (rows >= 16);
        if (!ly.is_global) {
            if (fp8_fast_dec) {
                int blocks = (ly.w_fused.N + 15) / 16;
                ink_fp8_tc_m8_k64_u4_pf<true, true, 8, 2><<<blocks, 256, 0, st>>>(
                    q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, nullptr, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H, 0);
            } else if (mxfp8_fast_dec) {
                if (rows == 1) {
                    int blocks = (ly.w_fused.N + 7) / 8;
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(128), 0, st,
                        ink_mxfp8_gemv_2r_nc_pf<1, true, true>, q_in, (const __nv_fp8_e4m3*)ly.w_fused.d_fp8, (const uint8_t*)ly.w_fused.d_mxfp8_s, (void*)nullptr, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, 1, ly.w_fused.N, H, 0);
                } else {
                    int blocks = (ly.w_fused.N + 15) / 16;
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(256), 0, st, ink_mxfp8_tc_m8_k64_u4_pf<true, true, 16, 8, 2>, q_in, (const __nv_fp8_e4m3*)ly.w_fused.d_fp8, (const uint8_t*)ly.w_fused.d_mxfp8_s, (void*)nullptr, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H, 0);
                }
            } else if (mxfp8_fast_pf) {
                if (!q0_mxfp8_fused) {
                    const int Mpad = (rows + 127) & ~127;
                    dim3 qg(((H >> 3) + 255) / 256, Mpad, 1);
                    ink_quantize_mxfp8_2d_v2<<<qg, 256, 0, st>>>(q_in, d_x_fp8, d_x_mxfp8_s, rows, H);
                }
                mxfp8_gemm_lt_raw(ly.w_fused, d_x_fp8, d_x_mxfp8_s, rows, d_qkvrg_out, st);
                dim3 gs(((15104 / 8) + 255) / 256, rows, 1);
                ink_split_qkvrg_vec4<<<gs, 256, 0, st>>>(d_qkvrg_out, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows);
            } else if (fp8_fast_pf) {
                ink_quantize_act_fp8_1pass<<<rows, H / 8, 0, st>>>(q_in, d_x_fp8, d_x_fp8_s, rows, H);
                fp8_gemm_lt_raw(ly.w_fused, d_x_fp8, rows, d_qkvrg_out, st);
                dim3 gs(((15104 / 4) + 255) / 256, rows, 1);
                ink_split_qkvrg_scaled<<<gs, 256, 0, st>>>(d_qkvrg_out, d_x_fp8_s, ly.w_fused.d_fp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows);
            } else {
                linear_forward(ly.w_fused, q_in, rows, d_qkvrg_out, false, st);
                if (rows == 1) {
                    q_ptr = d_qkvrg_out;
                    k_ptr = d_qkvrg_out + 6144;
                    v_ptr = d_qkvrg_out + 7168;
                    r_ptr = d_qkvrg_out + 8192;
                    g_ptr = d_qkvrg_out + 8960;
                } else {
                    dim3 gs(((15104 / 8) + 255) / 256, rows, 1);
                    ink_split_qkvrg_vec4<<<gs, 256, 0, st>>>(d_qkvrg_out, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows);
                }
            }
        } else {
            if (!skip_l47_now) {
            if (fp8_fast_dec) {
                int blocks = (ly.w_fused.N + 15) / 16;
                ink_fp8_tc_m8_k64_u4_pf<true, false, 8, 2><<<blocks, 256, 0, st>>>(
                    q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, nullptr, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H, 0);
            } else if (mxfp8_fast_dec) {
                if (rows == 1) {
                    int blocks = (ly.w_fused.N + 7) / 8;
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(128), 0, st,
                        ink_mxfp8_gemv_2r_nc_pf<1, true, false>, q_in, (const __nv_fp8_e4m3*)ly.w_fused.d_fp8, (const uint8_t*)ly.w_fused.d_mxfp8_s, (void*)nullptr, d_q_raw, (uint16_t*)nullptr, (uint16_t*)nullptr, d_rel_raw, d_gate, 1, ly.w_fused.N, H, 0);
                } else {
                    int blocks = (ly.w_fused.N + 15) / 16;
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(256), 0, st, ink_mxfp8_tc_m8_k64_u4_pf<true, false, 16, 8, 2>, q_in, (const __nv_fp8_e4m3*)ly.w_fused.d_fp8, (const uint8_t*)ly.w_fused.d_mxfp8_s, (void*)nullptr, d_q_raw, (uint16_t*)nullptr, (uint16_t*)nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H, 0);
                }
            } else if (mxfp8_fast_pf) {
                if (!q0_mxfp8_fused) {
                    const int Mpad = (rows + 127) & ~127;
                    dim3 qg(((H >> 3) + 255) / 256, Mpad, 1);
                    ink_quantize_mxfp8_2d_v2<<<qg, 256, 0, st>>>(q_in, d_x_fp8, d_x_mxfp8_s, rows, H);
                }
                mxfp8_gemm_lt_raw(ly.w_fused, d_x_fp8, d_x_mxfp8_s, rows, d_qkvrg_out, st);
                dim3 gs(((13056 / 8) + 255) / 256, rows, 1);
                ink_split_qrg_vec4<<<gs, 256, 0, st>>>(d_qkvrg_out, d_q_raw, d_rel_raw, d_gate, rows);
            } else if (fp8_fast_pf) {
                ink_quantize_act_fp8_1pass<<<rows, H / 8, 0, st>>>(q_in, d_x_fp8, d_x_fp8_s, rows, H);
                fp8_gemm_lt_raw(ly.w_fused, d_x_fp8, rows, d_qkvrg_out, st);
                dim3 gs(((13056 / 4) + 255) / 256, rows, 1);
                ink_split_qrg_scaled<<<gs, 256, 0, st>>>(d_qkvrg_out, d_x_fp8_s, ly.w_fused.d_fp8_s, d_q_raw, d_rel_raw, d_gate, rows);
            } else {
                linear_forward(ly.w_fused, q_in, rows, d_qkvrg_out, false, st);
                if (rows == 1) {
                    q_ptr = d_qkvrg_out;
                    r_ptr = d_qkvrg_out + 6144;
                    g_ptr = d_qkvrg_out + 6912;
                } else {
                    dim3 gs(((13056 / 8) + 255) / 256, rows, 1);
                    ink_split_qrg_vec4<<<gs, 256, 0, st>>>(d_qkvrg_out, d_q_raw, d_rel_raw, d_gate, rows);
                }
            }
            } // end if (!skip_l47_now)
            if (!is_b5_pass2) {
                linear_forward(ly.wk, k_in, rows, d_k_raw, false, st);
                linear_forward(ly.wv, v_in, rows, d_v_raw, false, st);
            }
        }
        // Optional hot-loadable LoRA residual add for q, k, v, gate (CUDA-graph safe on rows <= MTP_BLOCK!)
        if (lora.active && lora.rank > 0) {
            const int r = lora.rank;
            const bool graph_safe = (rows <= MTP_BLOCK);
            if (is_b5_pass2) {
                // Pass 2 skips K/V completely: apply only Q and Gate base LoRA!
                if (graph_safe || lora.has_proj[l][kLoraQ]) {
                    ink_lora_residual_add(cublas, q_in, lora.d_A[l][kLoraQ], lora.d_B[l][kLoraQ], q_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraQ), lora.h_scales[l][kLoraQ],
                                          rows, Q_DIM, H, r, st, lora.max_rows_cap);
                }
                if (graph_safe || lora.has_proj[l][kLoraGate]) {
                    ink_lora_residual_add(cublas, q_in, lora.d_A[l][kLoraGate], lora.d_B[l][kLoraGate], g_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraGate), lora.h_scales[l][kLoraGate],
                                          rows, Q_DIM, H, r, st, lora.max_rows_cap);
                }
            } else if (graph_safe) {
                // Fused 2-launch Split-K + compact tile-grid Q/K/V/Gate LoRA across ALL 48 layers (local AND global!)
                LoraProj4Args pa{};
                pa.X[0] = q_in; pa.A[0] = lora.d_A[l][kLoraQ];    pa.B[0] = lora.d_B[l][kLoraQ];    pa.Y[0] = q_ptr; pa.d_scale[0] = lora.scale_ptr(l, kLoraQ);    pa.scale_imm[0] = lora.h_scales[l][kLoraQ];    pa.N[0] = Q_DIM;
                pa.X[1] = k_in; pa.A[1] = lora.d_A[l][kLoraK];    pa.B[1] = lora.d_B[l][kLoraK];    pa.Y[1] = k_ptr; pa.d_scale[1] = lora.scale_ptr(l, kLoraK);    pa.scale_imm[1] = lora.h_scales[l][kLoraK];    pa.N[1] = KV_DIM;
                pa.X[2] = v_in; pa.A[2] = lora.d_A[l][kLoraV];    pa.B[2] = lora.d_B[l][kLoraV];    pa.Y[2] = v_ptr; pa.d_scale[2] = lora.scale_ptr(l, kLoraV);    pa.scale_imm[2] = lora.h_scales[l][kLoraV];    pa.N[2] = KV_DIM;
                pa.X[3] = q_in; pa.A[3] = lora.d_A[l][kLoraGate]; pa.B[3] = lora.d_B[l][kLoraGate]; pa.Y[3] = g_ptr; pa.d_scale[3] = lora.scale_ptr(l, kLoraGate); pa.scale_imm[3] = lora.h_scales[l][kLoraGate]; pa.N[3] = Q_DIM;
                ink_lora_residual_add_qkvg_fused(cublas, pa, lora.d_h_tmp, rows, H, r, lora.max_rows_cap, st);
            } else {
                if (!skip_l47_now && (graph_safe || lora.has_proj[l][kLoraQ])) {
                    ink_lora_residual_add(cublas, q_in, lora.d_A[l][kLoraQ], lora.d_B[l][kLoraQ], q_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraQ), lora.h_scales[l][kLoraQ],
                                          rows, Q_DIM, H, r, st);
                }
                if (graph_safe || lora.has_proj[l][kLoraK]) {
                    ink_lora_residual_add(cublas, k_in, lora.d_A[l][kLoraK], lora.d_B[l][kLoraK], k_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraK), lora.h_scales[l][kLoraK],
                                          rows, KV_DIM, H, r, st);
                }
                if (graph_safe || lora.has_proj[l][kLoraV]) {
                    ink_lora_residual_add(cublas, v_in, lora.d_A[l][kLoraV], lora.d_B[l][kLoraV], v_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraV), lora.h_scales[l][kLoraV],
                                          rows, KV_DIM, H, r, st);
                }
                if (!skip_l47_now && (graph_safe || lora.has_proj[l][kLoraGate])) {
                    ink_lora_residual_add(cublas, q_in, lora.d_A[l][kLoraGate], lora.d_B[l][kLoraGate], g_ptr,
                                          lora.d_h_tmp, lora.scale_ptr(l, kLoraGate), lora.h_scales[l][kLoraGate],
                                          rows, Q_DIM, H, r, st);
                }
            }
        }
        // Optional StepFun B5 Pass-2 dedicated LoRA on wq!
        if (is_b5_pass2 && loop_b5.p2_rank > 0) {
            const bool graph_safe = (rows <= MTP_BLOCK);
            if (graph_safe || loop_b5.has_p2_proj[b5_li][0]) {
                ink_lora_residual_add(cublas, q_in, loop_b5.d_p2_A[b5_li][0], loop_b5.d_p2_B[b5_li][0], q_ptr,
                                      loop_b5.d_p2_h_tmp, loop_b5.p2_scale_ptr(b5_li, 0), loop_b5.h_p2_scales[b5_li][0],
                                      rows, Q_DIM, H, loop_b5.p2_rank, st, loop_b5.rows_cap);
            }
        }
        if (rows >= 32) {
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            if (!skip_l47_now) {
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    Q_HEADS, rows, H, &alpha,
                    ly.d_sink_w, CUDA_R_16BF, H,
                    q_in, CUDA_R_16BF, H, &beta,
                    d_sink, CUDA_R_16BF, Q_HEADS,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            if (ly.is_global && !is_b5_pass2) {
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    32, rows, H, &alpha,
                    ly.d_k_sconv_proj, CUDA_R_16BF, H,
                    k_in, CUDA_R_16BF, H, &beta,
                    d_k_dyn, CUDA_R_32F, 32,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INKD_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    32, rows, H, &alpha,
                    ly.d_v_sconv_proj, CUDA_R_16BF, H,
                    v_in, CUDA_R_16BF, H, &beta,
                    d_v_dyn, CUDA_R_32F, 32,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        } else if (rows <= 8) {
            launch_ink_rowdot_fast(q_in, ly.d_sink_w, d_sink, rows, Q_HEADS, H, 1 /*bf16*/, 0, st);
            if (ly.is_global && !is_b5_pass2) {
                launch_ink_rowdot_fast(k_in, ly.d_k_sconv_proj, d_k_dyn, rows, 32, H, 0 /*f32*/, 0, st);
                launch_ink_rowdot_fast(v_in, ly.d_v_sconv_proj, d_v_dyn, rows, 32, H, 0 /*f32*/, 0, st);
            }
        } else {
            launch_ink2_rowdot(q_in, ly.d_sink_w, d_sink, rows, Q_HEADS, H, 1 /*bf16*/, 0, st);
            if (ly.is_global && !is_b5_pass2) {
                launch_ink2_rowdot(k_in, ly.d_k_sconv_proj, d_k_dyn, rows, 32, H, 0 /*f32*/, 0, st);
                launch_ink2_rowdot(v_in, ly.d_v_sconv_proj, d_v_dyn, rows, 32, H, 0 /*f32*/, 0, st);
            }
        }
        add_ms(prof.dense_ms, td);

        // ds41d Ch. 127: prefetch layer l's wo (+ router_w) into L2 concurrently with 2c sconv + 2d attention!
        if (rows <= MTP_BLOCK) l2_prefetch_post_begin(l, st);
        // 2c. K/V short convs (skipped completely on StepFun B5 Pass 2 — frozen Pass-1 KV!)
        auto tc = tic();
        if (!is_b5_pass2) {
        if (!ly.is_global) {
            if (multi_slot) {
                dim3 gck((KV_DIM + 255) / 256, 2 * n_batch_segs, (max_seg_rows + 31) / 32);
                ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gck, dim3(256), 0, st,
                    ink_conv_static_kv_batched,
                    (const uint16_t*)k_ptr, (const uint16_t*)v_ptr,
                    d_conv_k[l], d_conv_v[l],
                    (const uint16_t*)ly.d_k_sconv_w, (const uint16_t*)ly.d_v_sconv_w,
                    d_k_conv, d_v_conv,
                    capture_conv_hist ? d_conv_k_hist[l] : (float*)nullptr,
                    capture_conv_hist ? d_conv_v_hist[l] : (float*)nullptr,
                    (const int4*)d_conv_segs, n_batch_segs, static_cast<long long>(3 * KV_DIM), KV_DIM);
            } else {
                dim3 gck((KV_DIM + 255) / 256, 2, (rows + 31) / 32);
                ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gck, dim3(256), 0, st, ink_conv_static_kv_fast,
                    (const uint16_t*)k_ptr, d_conv_k[l], (const uint16_t*)ly.d_k_sconv_w, d_k_conv, capture_conv_hist ? d_conv_k_hist[l] : (float*)nullptr,
                    (const uint16_t*)v_ptr, d_conv_v[l], (const uint16_t*)ly.d_v_sconv_w, d_v_conv, capture_conv_hist ? d_conv_v_hist[l] : (float*)nullptr,
                    KV_DIM, rows);
            }
        } else {
            InkConvArgs cka{};
            cka.x = k_ptr; cka.state = d_conv_k[l]; cka.w = ly.d_k_sconv_w;
            cka.dyn = d_k_dyn;
            cka.out = d_k_conv; cka.hist = capture_conv_hist ? d_conv_k_hist[l] : nullptr;
            cka.parts = 1; cka.x_bf16 = 1; cka.round_in = 0;
            cka.heads = KV_HEADS; cka.C = KV_DIM; cka.rows = rows; cka.mode = 0;
            if (multi_slot) {
                cka.segs = d_conv_segs;
                cka.state_stride = static_cast<long long>(3 * KV_DIM);
                launch_ink2_conv_batched(cka, n_batch_segs, max_seg_rows, st);
            } else {
                launch_ink2_conv(cka, st);
            }

            InkConvArgs cva = cka;
            cva.x = v_ptr; cva.state = d_conv_v[l]; cva.w = ly.d_v_sconv_w;
            cva.dyn = d_v_dyn;
            cva.out = d_v_conv; cva.hist = capture_conv_hist ? d_conv_v_hist[l] : nullptr;
            if (multi_slot) {
                launch_ink2_conv_batched(cva, n_batch_segs, max_seg_rows, st);
            } else {
                launch_ink2_conv(cva, st);
            }
        }
        }  // end if (!is_b5_pass2)
        add_ms(prof.sconv_ar_ms, tc);

        // 2d. Prep + Relative bias table + Attention + Merge
        auto ta = tic();
        int ring = ly.is_global ? global_ring : (elastic_bank1_active ? SWA_RING : layer_swa_ring[l]);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        const int pos_hi = max_pos_hi;
        if (!ly.is_global) {
            const int chunk = 256;
            const bool need_swa_microtile = !is_b5_pass2 && (max_seg_rows + SWA_WIN - 1 > ring);
            const int elastic_li = elastic_bank1_active ? elastic_b1.local_layer_idx[l] : -1;
            const ElasticSlotSwaDesc* d_eswa = elastic_bank1_active
                ? (elastic_b1.d_swa_descs + static_cast<size_t>(elastic_li) * kMaxSlotsCap)
                : nullptr;
            if (need_swa_microtile) {
                // Micro-tile local SWA prep + slide attention in <= SWA_WIN=1024 slices per segment inside `ring`
                // so prep NEVER overwrites live keys needed by earlier queries (100% causally exact & 0 cross-segment bleed!).
                for (const auto& t : swa_tiles) {
                    uint16_t* kc_t = elastic_bank1_active
                        ? (elastic_b1.slots[t.slot_id].d_swa_slab + static_cast<size_t>(2 * elastic_li + 0) * swa_slot_elems)
                        : d_kc[l];
                    uint16_t* vc_t = elastic_bank1_active
                        ? (elastic_b1.slots[t.slot_id].d_swa_slab + static_cast<size_t>(2 * elastic_li + 1) * swa_slot_elems)
                        : d_vc[l];
                    launch_ink2_prep(
                        q_ptr + static_cast<size_t>(t.m0) * Q_DIM,
                        d_k_conv + static_cast<size_t>(t.m0) * KV_DIM,
                        d_v_conv + static_cast<size_t>(t.m0) * KV_DIM,
                        r_ptr + static_cast<size_t>(t.m0) * REL_DIM,
                        ly.d_q_scale, ly.d_rel_scale, d_rpos + t.m0, d_rseg + t.m0, reinterpret_cast<const InkSeg*>(d_segs),
                        d_q_prep + static_cast<size_t>(t.m0) * Q_DIM,
                        d_rel_prep + static_cast<size_t>(t.m0) * REL_DIM,
                        kc_t, vc_t,
                        t.mc, Q_HEADS, KV_HEADS, ring, 0,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
                    launch_ink2_attn_slide(
                        d_q_prep, kc_t, vc_t, d_rel_prep, ly.d_rel_proj,
                        reinterpret_cast<const InkSeg*>(d_segs) + t.seg_idx, d_sink, g_ptr, d_att_out,
                        t.mc, Q_HEADS, KV_HEADS, ring, SWA_WIN, chunk, attn_scale, st);
                }
            } else {
                if (is_b5_pass2) {
                    dim3 gpq(rows, Q_HEADS, 1);
                    ink_prep_q_only<<<gpq, 32, 0, st>>>(
                        q_ptr, r_ptr, ly.d_q_scale, ly.d_rel_scale, d_rpos,
                        d_q_prep, d_rel_prep, Q_HEADS, /*is_global=*/0,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f);
                } else if (elastic_bank1_active) {
                    dim3 gprep(rows, Q_HEADS + 2 * KV_HEADS, 1);
                    ink_launch_pdl(ink_env_pdl_enabled() && rows <= 16, gprep, dim3(32), 0, st,
                        ink_prep_swa_elastic,
                        (const uint16_t*)q_ptr, (const uint16_t*)d_k_conv, (const uint16_t*)d_v_conv, (const uint16_t*)r_ptr,
                        (const uint16_t*)ly.d_q_scale, (const uint16_t*)ly.d_rel_scale,
                        (const int*)d_rpos, (const int*)d_rslot,
                        d_q_prep, d_rel_prep, d_eswa,
                        Q_HEADS, KV_HEADS, ring,
                        22.627416997969522f, 8.0f, 1e-6f);
                } else {
                    launch_ink2_prep(
                        q_ptr, d_k_conv, d_v_conv, r_ptr,
                        ly.d_q_scale, ly.d_rel_scale, d_rpos, d_rseg, reinterpret_cast<const InkSeg*>(d_segs),
                        d_q_prep, d_rel_prep, d_kc[l], d_vc[l],
                        rows, Q_HEADS, KV_HEADS, ring, 0,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
                }
                if (rows > 16) {
                    // Per-segment SWA slide attention guarantees 0.000000 cross-segment bleed while keeping dense/EXL3 100% batched!
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const uint16_t* kc_s = elastic_bank1_active
                            ? (elastic_b1.slots[sl].d_swa_slab + static_cast<size_t>(2 * elastic_li + 0) * swa_slot_elems)
                            : d_kc[l];
                        const uint16_t* vc_s = elastic_bank1_active
                            ? (elastic_b1.slots[sl].d_swa_slab + static_cast<size_t>(2 * elastic_li + 1) * swa_slot_elems)
                            : d_vc[l];
                        launch_ink2_attn_slide(
                            d_q_prep, kc_s, vc_s, d_rel_prep, ly.d_rel_proj,
                            reinterpret_cast<const InkSeg*>(d_segs) + s, d_sink, g_ptr, d_att_out,
                            seg_nrows[s], Q_HEADS, KV_HEADS, ring, SWA_WIN, chunk, attn_scale, st);
                    }
                } else {
                    if (rows > rel_tab_max_rows) {
                        throw std::runtime_error("SWA d_rel_tab overflow: rows=" + std::to_string(rows) +
                                                 " > rel_tab_max_rows=" + std::to_string(rel_tab_max_rows));
                    }
                    if (rows <= 2) {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS * 4), dim3(32), 0, st,
                            ink_rel_table_fast_s4, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    } else {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS), dim3(128), 0, st,
                            ink_rel_table_fast, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    }
                    const int grid_z = max_swa_grid_z;
                    if (elastic_bank1_active || (grid_z <= 2 && rows <= 16)) {
                        // Single-launch 4-warp TC + QKPV L2 merge on short/mid context (and all pos on Elastic Bank-1!)
                        constexpr int n_sp = 4;
                        dim3 gq(rows, KV_HEADS, n_sp);
                        ink_swa_attn_decode_qkpv<<<gq, 128, 0, st>>>(
                            d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                            reinterpret_cast<const InkSeg*>(d_segs), d_rpos, d_rseg,
                            d_sink, g_ptr, d_part_o, d_part_ml, d_qkpv_counts, d_att_out,
                            ring, SWA_WIN, n_sp, attn_scale,
                            d_eswa, elastic_bank1_active ? d_rslot : nullptr);
                    } else {
                        const int chunks_stride = 6;
                        launch_ink2_attn(
                            d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                            reinterpret_cast<const InkSeg*>(d_segs), d_tiles, d_part_o, d_part_ml,
                            n_tiles, grid_z, Q_HEADS, KV_HEADS, ring, SWA_WIN, chunk, 0, chunks_stride,
                            attn_scale, 0, false, st);
                        launch_ink2_merge(
                            d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_att_out,
                            rows, Q_HEADS, SWA_WIN, chunk, 0, chunks_stride, 1, st);
                    }
                }
            }
        } else {
            const int* rslot_ptr = (multi_slot || elastic_bank1_active) ? d_rslot : nullptr;
            const ElasticSlotGlobalDesc* d_eglob = elastic_bank1_active
                ? (elastic_b1.d_glob_descs + static_cast<size_t>(l / 6) * kMaxSlotsCap)
                : nullptr;
            if (is_b5_pass2) {
                dim3 gpq(rows, Q_HEADS, 1);
                ink_prep_q_only<<<gpq, 32, 0, st>>>(
                    q_ptr, r_ptr, ly.d_q_scale, ly.d_rel_scale, d_rpos,
                    d_q_prep, d_rel_prep, Q_HEADS, /*is_global=*/1,
                    22.627416997969522f, 8.0f, 8192.0f, 0.1f);
            } else if (cfg.kv_fp8) {
                int g = l / 6;
                dim3 gprep(rows, Q_HEADS + 2 * KV_HEADS, 1);
                if (shadow_kv_active) {
                    const int pos_lo_w = seg_pos0[0];
                    const int pos_hi_w = seg_pos0[0] + rows - 1;
                    if (!shadow_hoist_write) {
                        shadow_kv.prepare_write_pages(g, pos_lo_w, pos_hi_w, st, d2h_stream, /*flush_partial=*/(rows > 16));
                    }
                    ink_launch_pdl(ink_env_pdl_enabled() && rows <= 16, gprep, dim3(32), 0, st,
                        ink_prep_global_fp8_dsa_k_shadow,
                        (const uint16_t*)q_ptr, (const uint16_t*)d_k_conv, (const uint16_t*)d_v_conv, (const uint16_t*)r_ptr,
                        (const uint16_t*)ly.d_q_scale, (const uint16_t*)ly.d_rel_scale, (const int*)d_rpos,
                        d_q_prep, d_rel_prep,
                        shadow_kv.d_pool[g], (const int32_t*)shadow_kv.d_page_table[g], (ShadowHeadPage* const*)shadow_kv.d_host_slabs[g],
                        (const float*)(dsa_enabled ? d_dsa_wk[g] : nullptr),
                        dsa_enabled ? d_dsa_idx_k[g] : (__nv_fp8_e4m3*)nullptr,
                        dsa_enabled ? d_dsa_idx_ks[g] : (half*)nullptr,
                        Q_HEADS, KV_HEADS, ring,
                        shadow_kv.num_gpu_pages, shadow_kv.max_pages,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f);
                    if (!shadow_hoist_write) {
                        shadow_kv.mirror_written_pages_async(g, pos_lo_w, pos_hi_w, /*flush_partial=*/(rows > 16), st, d2h_stream);
                    }
                } else {
                    // Fused Global FP8 Prep + DSA Key Projection (eliminates 2nd launch & DRAM roundtrip of kc_fp8!)
                    ink_launch_pdl(ink_env_pdl_enabled() && rows <= 16, gprep, dim3(32), 0, st,
                        ink_prep_global_fp8_dsa_k,
                        (const uint16_t*)q_ptr, (const uint16_t*)d_k_conv, (const uint16_t*)d_v_conv, (const uint16_t*)r_ptr,
                        (const uint16_t*)ly.d_q_scale, (const uint16_t*)ly.d_rel_scale, (const int*)d_rpos,
                        d_q_prep, d_rel_prep,
                        d_kc_fp8[g], d_kc_sf[g], d_vc_fp8[g], d_vc_sf[g],
                        (const float*)(dsa_enabled ? d_dsa_wk[g] : nullptr),
                        dsa_enabled ? d_dsa_idx_k[g] : (__nv_fp8_e4m3*)nullptr,
                        dsa_enabled ? d_dsa_idx_ks[g] : (half*)nullptr,
                        Q_HEADS, KV_HEADS, ring,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, rslot_ptr, d_eglob);
                }
            } else {
                launch_ink2_prep(
                    q_ptr, d_k_conv, d_v_conv, r_ptr,
                    ly.d_q_scale, ly.d_rel_scale, d_rpos, d_rseg, reinterpret_cast<const InkSeg*>(d_global_segs),
                    d_q_prep, d_rel_prep, d_kc[l], d_vc[l],
                    rows, Q_HEADS, KV_HEADS, ring, 1,
                    22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
                if (dsa_enabled) {
                    int g = l / 6;
                    dim3 gpk(rows, KV_HEADS, 1);
                    ink_dsa_project_k<false><<<gpk, 32, 0, st>>>(
                        d_kc[l], nullptr, d_dsa_wk[g], d_rpos, d_dsa_idx_k[g], d_dsa_idx_ks[g], ring, rslot_ptr);
                }
            }

            if (dsa_dump.active) {
                int g = l / 6;
                const char* suf = is_b5_pass2 ? "_p2" : "";
                std::vector<int> sel_rows;
                sel_rows.reserve(rows);
                for (int r = 0; r < rows; ++r) {
                    int pos = seg_pos0[0] + r;
                    if (pos >= dsa_dump.q_min_pos &&
                        (((pos - dsa_dump.q_min_pos) % dsa_dump.q_stride == 0) ||
                         (pos >= dsa_dump.total_len - dsa_dump.q_tail))) {
                        sel_rows.push_back(r);
                        if (g == 0 && !is_b5_pass2) dsa_dump.q_pos_recorded.push_back(pos);
                    }
                }
                if (!sel_rows.empty()) {
                    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                    auto dump_rows = [&](const uint16_t* d_src, int cols, const char* tag) {
                        std::vector<uint16_t> h_all(static_cast<size_t>(rows) * cols);
                        INKD_CUDA_CHECK(cudaMemcpy(h_all.data(), d_src, h_all.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        std::vector<uint16_t> h_sel(static_cast<size_t>(sel_rows.size()) * cols);
                        for (size_t i = 0; i < sel_rows.size(); ++i) {
                            std::memcpy(h_sel.data() + i * cols,
                                        h_all.data() + static_cast<size_t>(sel_rows[i]) * cols,
                                        static_cast<size_t>(cols) * sizeof(uint16_t));
                        }
                        char pbuf[512];
                        snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d%s.bf16", dsa_dump.out_dir.c_str(), tag, g, suf);
                        FILE* fp = fopen(pbuf, "ab");
                        if (!fp) throw std::runtime_error(std::string("Failed to open ") + pbuf);
                        fwrite(h_sel.data(), sizeof(uint16_t), h_sel.size(), fp);
                        fclose(fp);
                    };
                    dump_rows(d_q_prep, Q_DIM, "q_prep");
                    dump_rows(d_rel_prep, REL_DIM, "rel_prep");
                    dump_rows(d_sink, Q_HEADS, "sink");
                    if (dsa_dump.dump_qin && !is_b5_pass2) dump_rows(q_in, H, "q_in");
                }
            }

            if (skip_l47_now) {
                if (dsa_enabled) {
                    const int g = l / 6;
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const int cur_seg_nr = (n_batch_segs == 1) ? rows : seg_nrows[s];
                        const int s_hi = seg_pos0[s] + cur_seg_nr - 1;
                        const int wb = std::max(0, (s_hi - 32) / kDsaPrefixBlk);
                        if (wb > slot_dsa_blks_done[sl][g]) {
                            const int b_lo = slot_dsa_blks_done[sl][g] + 1;
                            const void* kc_sl = elastic_bank1_active
                                ? static_cast<const void*>(elastic_b1.slots[sl].d_kc_fp8[g])
                                : (cfg.kv_fp8
                                    ? static_cast<const void*>(d_kc_fp8[g] + static_cast<size_t>(sl) * glob_slot_elems)
                                    : static_cast<const void*>(d_kc[l] + static_cast<size_t>(sl) * glob_slot_elems));
                            const void* vc_sl = elastic_bank1_active
                                ? static_cast<const void*>(elastic_b1.slots[sl].d_vc_fp8[g])
                                : (cfg.kv_fp8
                                    ? static_cast<const void*>(d_vc_fp8[g] + static_cast<size_t>(sl) * glob_slot_elems)
                                    : static_cast<const void*>(d_vc[l] + static_cast<size_t>(sl) * glob_slot_elems));
                            const half* ks_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_kc_sf[g]
                                : (cfg.kv_fp8 ? (d_kc_sf[g] + static_cast<size_t>(sl) * glob_slot_sf_elems) : nullptr);
                            const half* vs_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_vc_sf[g]
                                : (cfg.kv_fp8 ? (d_vc_sf[g] + static_cast<size_t>(sl) * glob_slot_sf_elems) : nullptr);
                            float* ksum_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_dsa_ksum[g]
                                : (d_dsa_ksum[g] + static_cast<size_t>(sl) * dsa_slot_sum_elems);
                            float* vsum_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_dsa_vsum[g]
                                : (d_dsa_vsum[g] + static_cast<size_t>(sl) * dsa_slot_sum_elems);
                            const int ring_sl = elastic_bank1_active ? elastic_b1.slots[sl].ring : ring;
                            const int blks_sl = elastic_bank1_active ? elastic_b1.slots[sl].dsa_max_blks : dsa_max_blks;
                            if (shadow_kv_active) {
                                launch_dsa_update_kv_prefix_shadow(
                                    shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    ksum_sl, vsum_sl, shadow_kv.num_gpu_pages, shadow_kv.max_pages,
                                    dsa_max_blks, b_lo, wb, st);
                            } else if (cfg.kv_fp8) {
                                launch_dsa_update_kv_prefix<true>(
                                    kc_sl, ks_sl, vc_sl, vs_sl, ksum_sl, vsum_sl, ring_sl, blks_sl, b_lo, wb, st);
                            } else {
                                launch_dsa_update_kv_prefix<false>(
                                    kc_sl, ks_sl, vc_sl, vs_sl, ksum_sl, vsum_sl, ring_sl, blks_sl, b_lo, wb, st);
                            }
                            slot_dsa_blks_done[sl][g] = wb;
                            if (elastic_bank1_active) elastic_b1.slots[sl].dsa_blks_done[g] = wb;
                            if (sl == 0) dsa_prefix_blks_done[g] = wb;
                        }
                    }
                }
                add_ms(prof.attn_ms, ta);
                return;
            }
            // FP8 prefill v2 (rows > 16, ANY n_batch_segs 1..num_slots!) computes relBias on the fly in SRAM -> ZERO d_rel_tab!
            const bool use_fp8_prefill_v2 = cfg.kv_fp8 && (rows > 16);
            // On ShadowKV sparse decode with active paging, defer `ink_rel_table_fast` to overlap with PCIe5 page pull!
            const bool defer_rel_tab_shadow = shadow_kv_active && !shadow_kv.is_all_resident(l / 6) &&
                                              !use_fp8_prefill_v2 && (rows <= 16) &&
                                              dsa_enabled && (pos_hi >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
            if (!use_fp8_prefill_v2 && !defer_rel_tab_shadow) {
                if (rows > rel_tab_max_rows) {
                    throw std::runtime_error("Global d_rel_tab overflow: rows=" + std::to_string(rows) +
                                             " > rel_tab_max_rows=" + std::to_string(rel_tab_max_rows) +
                                             " (n_batch_segs=" + std::to_string(n_batch_segs) + ", kv_fp8=" +
                                             std::to_string(cfg.kv_fp8 ? 1 : 0) + ")");
                }
                if (rows >= 32) {
                    // Tensor-Core rel_table GEMM on 8 global layers: tab[rows*48, 1024] = rel[rows*48, 16] @ proj[16, 1024]!
                    float alpha = 1.0f, beta = 0.0f;
                    INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
                    INKD_CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        REL_EXTENT, rows * Q_HEADS, D_REL, &alpha,
                        ly.d_rel_proj, CUDA_R_16BF, REL_EXTENT,
                        d_rel_prep, CUDA_R_16BF, D_REL, &beta,
                        d_rel_tab, CUDA_R_16BF, REL_EXTENT,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                } else {
                    if (rows <= 2) {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS * 4), dim3(32), 0, st,
                            ink_rel_table_fast_s4, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    } else {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS), dim3(128), 0, st,
                            ink_rel_table_fast, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    }
                }
            }
            if (!dsa_enabled && !cfg.kv_fp8) {
                const int chunk = 16384;
                if (rows <= 16) {
                    const int subs = 16;  // 16384 / 1024
                    const int n_sub = (pos_hi / 1024) + 1;
                    launch_ink2_attn(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                        reinterpret_cast<const InkSeg*>(d_global_segs), d_tiles, d_part_o, d_part_ml,
                        n_tiles, n_sub, Q_HEADS, KV_HEADS, ring, 0, chunk, 0, n_sub,
                        attn_scale, 1 /*split*/, false, st);
                    launch_ink2_merge(
                        d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_att_out,
                        rows, Q_HEADS, 0, chunk, 0, n_sub, subs, st);
                } else {
                    const int n_chk = (pos_hi / chunk) + 1;
                    // Fused 128-pair 3-stage cp.async + ldmatrix4 global prompt attention (per-segment for 0 bleed!)
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int s_hi = seg_pos0[s] + seg_nrows[s] - 1;
                        const int s_chk = (s_hi / chunk) + 1;
                        launch_ink2_attn_prompt(
                            d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                            reinterpret_cast<const InkSeg*>(d_global_segs) + s, d_part_o, d_part_ml,
                            seg_nrows[s], s_chk, Q_HEADS, KV_HEADS, ring, chunk, 0, n_chk, attn_scale, st);
                    }
                    launch_ink2_merge(
                        d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_att_out,
                        rows, Q_HEADS, 0, chunk, 0, n_chk, 1, st);
                }
            } else {
                // Gate-2 Native Blackwell sm_120a DSA + Optional FP8 Global KV Path!
                const int g = l / 6;
                const void* kc_p = cfg.kv_fp8 ? static_cast<const void*>(d_kc_fp8[g]) : static_cast<const void*>(d_kc[l]);
                const void* vc_p = cfg.kv_fp8 ? static_cast<const void*>(d_vc_fp8[g]) : static_cast<const void*>(d_vc[l]);
                const half* ks_p = cfg.kv_fp8 ? d_kc_sf[g] : nullptr;
                const half* vs_p = cfg.kv_fp8 ? d_vc_sf[g] : nullptr;

                if (dsa_enabled) {
                    if (!is_b5_pass2) {
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const int cur_seg_nr = (n_batch_segs == 1) ? rows : seg_nrows[s];
                        const int s_hi = seg_pos0[s] + cur_seg_nr - 1;
                        const int wb = std::max(0, (s_hi - 32) / kDsaPrefixBlk);
                        if (wb > slot_dsa_blks_done[sl][g]) {
                            const int b_lo = slot_dsa_blks_done[sl][g] + 1;
                            const void* kc_sl = elastic_bank1_active
                                ? static_cast<const void*>(elastic_b1.slots[sl].d_kc_fp8[g])
                                : (cfg.kv_fp8
                                    ? static_cast<const void*>(d_kc_fp8[g] + static_cast<size_t>(sl) * glob_slot_elems)
                                    : static_cast<const void*>(d_kc[l] + static_cast<size_t>(sl) * glob_slot_elems));
                            const void* vc_sl = elastic_bank1_active
                                ? static_cast<const void*>(elastic_b1.slots[sl].d_vc_fp8[g])
                                : (cfg.kv_fp8
                                    ? static_cast<const void*>(d_vc_fp8[g] + static_cast<size_t>(sl) * glob_slot_elems)
                                    : static_cast<const void*>(d_vc[l] + static_cast<size_t>(sl) * glob_slot_elems));
                            const half* ks_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_kc_sf[g]
                                : (cfg.kv_fp8 ? (d_kc_sf[g] + static_cast<size_t>(sl) * glob_slot_sf_elems) : nullptr);
                            const half* vs_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_vc_sf[g]
                                : (cfg.kv_fp8 ? (d_vc_sf[g] + static_cast<size_t>(sl) * glob_slot_sf_elems) : nullptr);
                            float* ksum_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_dsa_ksum[g]
                                : (d_dsa_ksum[g] + static_cast<size_t>(sl) * dsa_slot_sum_elems);
                            float* vsum_sl = elastic_bank1_active
                                ? elastic_b1.slots[sl].d_dsa_vsum[g]
                                : (d_dsa_vsum[g] + static_cast<size_t>(sl) * dsa_slot_sum_elems);
                            const int ring_sl = elastic_bank1_active ? elastic_b1.slots[sl].ring : ring;
                            const int blks_sl = elastic_bank1_active ? elastic_b1.slots[sl].dsa_max_blks : dsa_max_blks;
                            if (shadow_kv_active) {
                                launch_dsa_update_kv_prefix_shadow(
                                    shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    ksum_sl, vsum_sl, shadow_kv.num_gpu_pages, shadow_kv.max_pages,
                                    dsa_max_blks, b_lo, wb, st);
                            } else if (cfg.kv_fp8) {
                                launch_dsa_update_kv_prefix<true>(
                                    kc_sl, ks_sl, vc_sl, vs_sl, ksum_sl, vsum_sl, ring_sl, blks_sl, b_lo, wb, st);
                            } else {
                                launch_dsa_update_kv_prefix<false>(
                                    kc_sl, ks_sl, vc_sl, vs_sl, ksum_sl, vsum_sl, ring_sl, blks_sl, b_lo, wb, st);
                            }
                            slot_dsa_blks_done[sl][g] = wb;
                            if (elastic_bank1_active) elastic_b1.slots[sl].dsa_blks_done[g] = wb;
                            if (sl == 0) dsa_prefix_blks_done[g] = wb;
                        }
                    }
                    }  // end if (!is_b5_pass2)
                    if (rows >= 32) {
                        dim3 gpq((rows + 31) / 32, Q_HEADS, 1);
                        ink_dsa_project_q_pf4<<<gpq, 256, 0, st>>>(
                            (const uint16_t*)d_q_prep, (const float*)d_dsa_wq[g], (const float*)d_dsa_alpha[g], d_dsa_idx_q, d_dsa_idx_qs, rows);
                    } else {
                        dim3 gpq(rows, Q_HEADS, 1);
                        ink_launch_pdl(ink_env_pdl_enabled() && rows <= 16, gpq, dim3(32), 0, st,
                            ink_dsa_project_q, (const uint16_t*)d_q_prep, (const float*)d_dsa_wq[g], (const float*)d_dsa_alpha[g], d_dsa_idx_q, d_dsa_idx_qs);
                    }
                }
                if (rows <= 16) {
                    // Decode (100% CUDA-Graph Safe via bucket_pos_hi matching dyn_z_g!)
                    const bool need_dsa = dsa_enabled && (pos_hi >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
                    if (need_dsa) {
                        const int eff_score_ring = elastic_bank1_active
                            ? std::min(arena_ring_cap, std::max(elastic_b1.max_allocated_ring(), 4096))
                            : global_ring;
                        const int bucket_pos_hi = ((pos_hi / 4096) + 1) * 4096 - 1;
                        const int max_far_hi = std::min(eff_score_ring - 1, bucket_pos_hi) - kDsaWLocal;
                        const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                        // Smoothly scale k_blk with context length (bucketed by bucket_pos_hi -> 100% CUDA-Graph safe up to 1M!)
                        const int k_blk = (n_far_max > 262144) ? 1024 : ((n_far_max > 65536 || rows > 8) ? 512 : 256);
                        const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                        if (multi_slot || elastic_bank1_active) {
                            dim3 gsc(n_kblk, KV_HEADS, n_batch_segs);
                            ink_launch_pdl(ink_env_pdl_enabled(), gsc, dim3(128), 0, st,
                                ink_dsa_score_fp8_tc_batched,
                                (const __nv_fp8_e4m3*)d_dsa_idx_q, (const float*)d_dsa_idx_qs,
                                (const __nv_fp8_e4m3*)d_dsa_idx_k[g], (const half*)d_dsa_idx_ks[g],
                                (const float*)d_dsa_qb[g], (const int*)d_rpos, (const int4*)d_conv_segs, d_dsa_scores,
                                eff_score_ring, k_blk, max_far_hi, eff_score_ring, d_eglob);
                        } else {
                            dim3 gsc(n_kblk, KV_HEADS, (rows + 7) / 8);
                            ink_launch_pdl(ink_env_pdl_enabled(), gsc, dim3(128), 0, st,
                                ink_dsa_score_fp8_tc,
                                (const __nv_fp8_e4m3*)d_dsa_idx_q, (const float*)d_dsa_idx_qs,
                                (const __nv_fp8_e4m3*)d_dsa_idx_k[g], (const half*)d_dsa_idx_ks[g],
                                (const float*)d_dsa_qb[g], (const int*)d_rpos, d_dsa_scores,
                                0, rows, ring, k_blk, max_far_hi, ring);
                        }
                        dim3 gtk(rows, KV_HEADS, 1);
                        ink_launch_pdl(ink_env_pdl_enabled(), gtk, dim3(256), 0, st,
                            ink_dsa_topk_hist, (const uint16_t*)d_dsa_scores, (const int*)d_rpos, d_dsa_topk, 0, eff_score_ring, cfg.dsa_topk);
                        if (shadow_kv_active) {
                            cudaStream_t pull_st = shadow_kv.pull_stream ? shadow_kv.pull_stream : copy_stream;
                            const bool skip_1row_prom = is_b5_pass2 && (rows == 1) && (cfg.shadow_kv_admit_mode >= 2);
                            shadow_kv.page_in_dsa_misses(
                                g, d_dsa_topk, d_rpos, /*row_off=*/0, rows, cfg.dsa_topk,
                                cfg.moe_spin_us, st, pull_st, /*topk_sorted=*/true, /*defer_wait=*/defer_rel_tab_shadow,
                                /*skip_single_row_promote=*/skip_1row_prom);
                            if (defer_rel_tab_shadow) {
                                if (rows <= 2) {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS * 4), dim3(32), 0, st,
                            ink_rel_table_fast_s4, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    } else {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows * Q_HEADS), dim3(128), 0, st,
                            ink_rel_table_fast, (const uint16_t*)d_rel_prep, (const uint16_t*)ly.d_rel_proj, d_rel_tab);
                    }
                                shadow_kv.wait_ready(g, st);
                            }
                        }
                    }
                    // Blackwell m16n8k16 TC + 2-Stage cp.async Raw-FP8 + QKPV single-launch L2 merge + PDL!
                    // n_splits=8 for M<=4 or long-context MTP (M<=6 && pos_hi>=4096; exact function of dyn_z_g -> 100% Graph-safe!)
                    const int n_splits = (rows <= 4 || (rows <= 6 && pos_hi >= 4096)) ? 8 : 4;
                    dim3 gatt(rows, KV_HEADS, n_splits);
                    if (shadow_kv_active) {
                        ink_launch_pdl(ink_env_pdl_enabled(), gatt, dim3(128), 0, st,
                            ink_dsa_attn_decode_tc_qkpv_shadow,
                            (const uint16_t*)d_q_prep, (const ShadowHeadPage*)shadow_kv.d_pool[g],
                            (const int32_t*)shadow_kv.d_page_table[g], (const ShadowHeadPage* const*)shadow_kv.d_host_slabs[g],
                            (const uint16_t*)d_rel_tab,
                            (const float*)(dsa_enabled ? d_dsa_ksum[g] : nullptr), (const float*)(dsa_enabled ? d_dsa_vsum[g] : nullptr),
                            (const uint16_t*)d_sink, (const uint16_t*)g_ptr, (const int*)d_rpos, (const int*)d_dsa_topk,
                            d_part_o, d_part_ml, d_qkpv_counts, d_att_out,
                            shadow_kv.num_gpu_pages, shadow_kv.max_pages,
                            dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, n_splits, attn_scale, cfg.dsa_virt_c);
                    } else if (cfg.kv_fp8) {
                        ink_launch_pdl(ink_env_pdl_enabled(), gatt, dim3(128), 0, st,
                            ink_dsa_attn_decode_tc_qkpv<true>,
                            (const uint16_t*)d_q_prep, kc_p, ks_p, vc_p, vs_p, (const uint16_t*)d_rel_tab,
                            (const float*)(dsa_enabled ? d_dsa_ksum[g] : nullptr), (const float*)(dsa_enabled ? d_dsa_vsum[g] : nullptr),
                            (const uint16_t*)d_sink, (const uint16_t*)g_ptr, (const int*)d_rpos, (const int*)d_dsa_topk,
                            d_part_o, d_part_ml, d_qkpv_counts, d_att_out,
                            ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, n_splits, attn_scale, cfg.dsa_virt_c, rslot_ptr, d_eglob);
                    } else {
                        ink_launch_pdl(ink_env_pdl_enabled(), gatt, dim3(128), 0, st,
                            ink_dsa_attn_decode_tc_qkpv<false>,
                            (const uint16_t*)d_q_prep, kc_p, ks_p, vc_p, vs_p, (const uint16_t*)d_rel_tab,
                            (const float*)(dsa_enabled ? d_dsa_ksum[g] : nullptr), (const float*)(dsa_enabled ? d_dsa_vsum[g] : nullptr),
                            (const uint16_t*)d_sink, (const uint16_t*)g_ptr, (const int*)d_rpos, (const int*)d_dsa_topk,
                            d_part_o, d_part_ml, d_qkpv_counts, d_att_out,
                            ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, n_splits, attn_scale, cfg.dsa_virt_c, rslot_ptr, (const ElasticSlotGlobalDesc*)nullptr);
                    }
                } else if (use_fp8_prefill_v2) {
                    // Global FP8 + DSA Prefill v2 (Per-segment loop over n_batch_segs: 100% segment isolation, ZERO d_rel_tab,
                    // full 128-pair FlashAttention + Transposed Score v2 + Raw-FP8 Far-2048, while all 48L EXL3 MoE stays 100% batched!)
                    int seg_r0 = 0;
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const int p0 = seg_pos0[s];
                        const int nr = seg_nrows[s];
                        const int ring_s = elastic_bank1_active ? elastic_b1.slots[sl].ring : ring;
                        const int blks_s = elastic_bank1_active ? elastic_b1.slots[sl].dsa_max_blks : dsa_max_blks;
                        const int sl_arg = elastic_bank1_active ? 0 : sl;
                        const __nv_fp8_e4m3* kc8_s = elastic_bank1_active ? elastic_b1.slots[sl].d_kc_fp8[g] : d_kc_fp8[g];
                        const half*          ks8_s = elastic_bank1_active ? elastic_b1.slots[sl].d_kc_sf[g]  : d_kc_sf[g];
                        const __nv_fp8_e4m3* vc8_s = elastic_bank1_active ? elastic_b1.slots[sl].d_vc_fp8[g] : d_vc_fp8[g];
                        const half*          vs8_s = elastic_bank1_active ? elastic_b1.slots[sl].d_vc_sf[g]  : d_vc_sf[g];
                        const float*        ksum_s = elastic_bank1_active ? elastic_b1.slots[sl].d_dsa_ksum[g] : d_dsa_ksum[g];
                        const float*        vsum_s = elastic_bank1_active ? elastic_b1.slots[sl].d_dsa_vsum[g] : d_dsa_vsum[g];
                        const __nv_fp8_e4m3* idx_k_sl = dsa_enabled
                            ? (elastic_bank1_active ? elastic_b1.slots[sl].d_dsa_idx_k[g] : (d_dsa_idx_k[g] + static_cast<size_t>(sl) * dsa_idx_k_slot_elems))
                            : nullptr;
                        const half* idx_ks_sl = dsa_enabled
                            ? (elastic_bank1_active ? elastic_b1.slots[sl].d_dsa_idx_ks[g] : (d_dsa_idx_ks[g] + static_cast<size_t>(sl) * glob_slot_sf_elems))
                            : nullptr;
                        const int sparse_pos = kDsaWSink + kDsaWLocal + cfg.dsa_topk;
                        const int n_dense = dsa_enabled ? std::max(0, std::min(nr, sparse_pos - p0)) : nr;
                        if (n_dense > 0) {
                            if (shadow_kv_active) {
                                launch_dsa_attn_fp8_128p_shadow<false>(
                                    d_q_prep, shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    d_rel_prep, ly.d_rel_proj, d_sink, g_ptr,
                                    nullptr, nullptr, d_att_out,
                                    seg_r0, n_dense, p0, shadow_kv.num_gpu_pages, shadow_kv.max_pages, attn_scale, st);
                            } else {
                                launch_dsa_attn_fp8_128p<false>(
                                    d_q_prep, kc8_s, ks8_s, vc8_s, vs8_s,
                                    d_rel_prep, ly.d_rel_proj, d_sink, g_ptr,
                                    nullptr, nullptr, d_att_out,
                                    seg_r0, n_dense, p0, ring_s, sl_arg, attn_scale, st);
                            }
                        }
                        constexpr int kSlabStreamMinRows = 512;
                        const int nr_sparse = std::max(0, nr - n_dense);
                        const bool use_slab_stream_pf =
                            shadow_kv_active && !shadow_kv.is_all_resident(g) && (nr_sparse >= kSlabStreamMinRows) &&
                            (dsa_slab_super_rows >= dsa_m_tile) && (expert_store.stage_buf != nullptr) &&
                            (expert_store.eff_wave_slot_bytes() >= ShadowKvManager::slab_bytes_per_layer());
                        if (use_slab_stream_pf) {
                            // Flash-ShadowKV Double-Buffered Contiguous Slab-Streamed Prefill (0 Extra VRAM, 55 GB/s PCIe5!):
                            //   1) Score+TopK all `sc_rows` (up to full 8192-row chunk!) into `d_dsa_topk`.
                            //   2) Sink+Local 128p into `d_slab_part_o/ml` (aliasing dead `d_dsa_scores`).
                            //   3) Ping-pong contiguous host slabs (32.5 MiB each, 12 slabs/half = 196K tok/half!)
                            //      into `expert_store.stage_buf` on `copy_stream` overlapped 100% with VRAM TC attention!
                            const size_t slab_bytes = ShadowKvManager::slab_bytes_per_layer();
                            const size_t half_bytes = expert_store.eff_wave_slot_bytes();
                            const int slabs_per_half = static_cast<int>(std::max<size_t>(1, half_bytes / slab_bytes));
                            expert_store.cancel_prefill_prefetch(copy_stream, copy_stream2, wave_ready_ev);
                            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev, 0));
                            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev_alt, 0));
                            shadow_kv.wait_d2h_if_busy(g, copy_stream);
                            shadow_kv.wait_d2h_if_busy(g, st);

                            for (int s0 = n_dense; s0 < nr; s0 += dsa_slab_super_rows) {
                                const int sc_rows = std::min(dsa_slab_super_rows, nr - s0);
                                const int super_grow0 = seg_r0 + s0;
                                const int super_pos_hi = p0 + s0 + sc_rows - 1;
                                const int super_far_hi = super_pos_hi - kDsaWLocal;
                                const int num_far_slabs = std::min(
                                    static_cast<int>(shadow_kv.host_slabs_h[g].size()),
                                    std::max(1, (super_far_hi >> (kShadowSlabPageShift + kShadowPageShift)) + 1));
                                const int n_batches = (num_far_slabs + slabs_per_half - 1) / slabs_per_half;
                                if (n_batches > kMaxPrefillWaves) {
                                    throw std::runtime_error("Flash-ShadowKV slab batches exceed kMaxPrefillWaves");
                                }

                                // Overlap Batch 0 H2D DMA into stage_buf Half 0 CONCURRENTLY with Phase 1 Score+TopK + Phase 2 128p!
                                auto enqueue_slab_batch = [&](int b) {
                                    const int hb = b & 1;
                                    const int slo = b * slabs_per_half;
                                    const int shi = std::min(num_far_slabs - 1, slo + slabs_per_half - 1);
                                    if (b >= 2) {
                                        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_done_ev[hb], 0));
                                    }
                                    uint8_t* dst_half = expert_store.stage_buf + static_cast<size_t>(hb) * half_bytes;
                                    for (int si = slo; si <= shi; ++si) {
                                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                                            dst_half + static_cast<size_t>(si - slo) * slab_bytes,
                                            shadow_kv.host_slabs_h[g][static_cast<size_t>(si)],
                                            slab_bytes, cudaMemcpyHostToDevice, copy_stream));
                                    }
                                    shadow_kv.stat_slab_h2d_bytes += static_cast<uint64_t>(shi - slo + 1) * slab_bytes;
                                    INKD_CUDA_CHECK(cudaEventRecord(wave_ready_ev[b], copy_stream));
                                };

                                if (s0 > n_dense) {
                                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_done_ev[0], 0));
                                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, wave_done_ev[1], 0));
                                }
                                enqueue_slab_batch(0);

                                // Phase 1: Score + TopK across all `sc_rows` into `d_dsa_topk[sc_rows, 8, k_far]`
                                // Dynamic compact score_stride & eff_tile inside existing d_dsa_scores (0 extra VRAM, 2x-16x fewer idx_k reads!)
                                const int super_n_far = std::max(1, super_far_hi - kDsaWSink + 1);
                                const int dyn_sc_stride = std::min(ring, std::max(4096, (super_n_far + 127) & ~127));
                                const int max_sc_rows = static_cast<int>((static_cast<size_t>(dsa_m_tile) * ring) / dyn_sc_stride);
                                const int dyn_tile = std::min(512, std::max(dsa_m_tile, (max_sc_rows / 32) * 32));
                                for (int m0 = 0; m0 < sc_rows; m0 += dyn_tile) {
                                    const int mc = std::min(dyn_tile, sc_rows - m0);
                                    const int grow0 = super_grow0 + m0;
                                    const int tile_pos_hi = p0 + s0 + m0 + mc - 1;
                                    const int max_far_hi = tile_pos_hi - kDsaWLocal;
                                    const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                                    const int k_blk = 2048;
                                    const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                                    dim3 gsc(n_kblk, KV_HEADS, (mc + 31) / 32);
                                    ink_dsa_score_fp8_tc_v2<<<gsc, 256, 0, st>>>(
                                        d_dsa_idx_q, d_dsa_idx_qs, idx_k_sl, idx_ks_sl,
                                        d_dsa_qb[g], d_rpos, d_dsa_scores,
                                        grow0, mc, ring, k_blk, max_far_hi, dyn_sc_stride);
                                    dim3 gtk(mc, KV_HEADS, 1);
                                    int* tk_dst = d_dsa_topk + static_cast<size_t>(m0) * KV_HEADS * cfg.dsa_topk;
                                    ink_dsa_topk_hist<<<gtk, 256, 0, st>>>(d_dsa_scores, d_rpos, tk_dst, grow0, dyn_sc_stride, cfg.dsa_topk);
                                }

                                // Phase 2: 128-pair Sink(64) + Local(1024) -> `d_slab_part_o, d_slab_part_ml` (aliases dead `d_dsa_scores`!)
                                launch_dsa_attn_fp8_128p_shadow<true>(
                                    d_q_prep, shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    d_rel_prep, ly.d_rel_proj, nullptr, nullptr,
                                    d_slab_part_o, d_slab_part_ml, nullptr,
                                    super_grow0, sc_rows, p0 + s0, shadow_kv.num_gpu_pages, shadow_kv.max_pages, attn_scale, st);

                                // Phase 3: Double-Buffered Ping-Pong Contiguous Slab Attention (100% VRAM TC speed!)
                                dim3 gfar(sc_rows, KV_HEADS, 1);
                                for (int b = 0; b < n_batches; ++b) {
                                    const int hb = b & 1;
                                    const int slo = b * slabs_per_half;
                                    const int shi = std::min(num_far_slabs - 1, slo + slabs_per_half - 1);
                                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[b], 0));
                                    if (b + 1 < n_batches) {
                                        enqueue_slab_batch(b + 1);
                                    }
                                    const ShadowHeadPage* d_slab_ptr = reinterpret_cast<const ShadowHeadPage*>(
                                        expert_store.stage_buf + static_cast<size_t>(hb) * half_bytes);
                                    if (b + 1 < n_batches) {
                                        ink_dsa_attn_fp8_far_v2_slab<false><<<gfar, 64, 0, st>>>(
                                            d_q_prep, d_slab_ptr, d_slab_part_o, d_slab_part_ml,
                                            d_sink, g_ptr, d_rpos, d_dsa_topk,
                                            d_dsa_ksum[g], d_dsa_vsum[g], d_att_out,
                                            super_grow0, slo, shi, dsa_max_blks, cfg.dsa_topk, attn_scale, cfg.dsa_virt_c);
                                    } else {
                                        ink_dsa_attn_fp8_far_v2_slab<true><<<gfar, 64, 0, st>>>(
                                            d_q_prep, d_slab_ptr, d_slab_part_o, d_slab_part_ml,
                                            d_sink, g_ptr, d_rpos, d_dsa_topk,
                                            d_dsa_ksum[g], d_dsa_vsum[g], d_att_out,
                                            super_grow0, slo, shi, dsa_max_blks, cfg.dsa_topk, attn_scale, cfg.dsa_virt_c);
                                    }
                                    INKD_CUDA_CHECK(cudaEventRecord(wave_done_ev[hb], st));
                                }
                            }
                            // Ensure subsequent MoE `stage_layer_experts` waits for slab attention to finish reading `stage_buf`!
                            INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
                            INKD_CUDA_CHECK(cudaEventRecord(down_done_ev_alt, st));
                        } else {
                            if (shadow_kv_active && nr > n_dense) {
                                shadow_kv.wait_d2h_if_busy(g, st);
                            }
                            for (int m0 = n_dense; m0 < nr; ) {
                            const int rem_rows = nr - m0;
                            const int seg_far_hi = (p0 + nr - 1) - kDsaWLocal;
                            const int seg_n_far = std::max(1, seg_far_hi - kDsaWSink + 1);
                            const int dyn_sc_stride = std::min(ring_s, std::max(4096, (seg_n_far + 127) & ~127));
                            const int sc_cap_ring = (arena_ring_cap > 0) ? arena_ring_cap : ring_s;
                            const int max_sc_rows = static_cast<int>((static_cast<size_t>(dsa_m_tile) * sc_cap_ring) / dyn_sc_stride);
                            const int eff_cap = std::min(dsa_part_cap_rows, dsa_topk_cap_rows);
                            const int eff_tile = std::min(eff_cap, std::max(dsa_m_tile, (max_sc_rows / 32) * 32));
                            const int mc = std::min(eff_tile, rem_rows);
                            const int grow0 = seg_r0 + m0;
                            const int tile_pos_hi = p0 + m0 + mc - 1;
                            const int max_far_hi = tile_pos_hi - kDsaWLocal;
                            const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                            const int k_blk = 2048;
                            const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                            dim3 gsc(n_kblk, KV_HEADS, (mc + 31) / 32);
                            ink_dsa_score_fp8_tc_v2<<<gsc, 256, 0, st>>>(
                                d_dsa_idx_q, d_dsa_idx_qs, idx_k_sl, idx_ks_sl,
                                d_dsa_qb[g], d_rpos, d_dsa_scores,
                                grow0, mc, ring_s, k_blk, max_far_hi, dyn_sc_stride);
                            dim3 gtk(mc, KV_HEADS, 1);
                            ink_dsa_topk_hist<<<gtk, 256, 0, st>>>(d_dsa_scores, d_rpos, d_dsa_topk, grow0, dyn_sc_stride, cfg.dsa_topk);
                            if (shadow_kv_active) {
                                // Prefill Zero-Thrash L2-Cached Direct Zero-Copy:
                                //   - When all_resident(g): 100% VRAM hit (0 paging!).
                                //   - When > cache_tokens: skip per-tile GPU hot-pool thrashing (`470 GB` 8x write-amp!)
                                //     so `ink_dsa_attn_fp8_far_v2_shadow` reads cold far tokens directly from mapped
                                //     host slabs via Blackwell's 128 MiB L2 cache (full eff_tile, 0 bit diffs!).
                                launch_dsa_attn_fp8_128p_shadow<true>(
                                    d_q_prep, shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    d_rel_prep, ly.d_rel_proj, nullptr, nullptr,
                                    d_part_o, d_part_ml, nullptr,
                                    grow0, mc, p0 + m0, shadow_kv.num_gpu_pages, shadow_kv.max_pages, attn_scale, st);
                                dim3 gfar(mc, KV_HEADS, 1);
                                ink_dsa_attn_fp8_far_v2_shadow<<<gfar, 64, 0, st>>>(
                                    d_q_prep, shadow_kv.d_pool[g], shadow_kv.d_page_table[g], shadow_kv.d_host_slabs[g],
                                    d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                    d_dsa_ksum[g], d_dsa_vsum[g], d_att_out,
                                    grow0, shadow_kv.num_gpu_pages, shadow_kv.max_pages,
                                    dsa_max_blks, cfg.dsa_topk, attn_scale, cfg.dsa_virt_c);
                            } else {
                                // Phase 1: 128-pair Sink(64) + Local(1024) w/ on-the-fly relBias -> d_part_o, d_part_ml
                                launch_dsa_attn_fp8_128p<true>(
                                    d_q_prep, kc8_s, ks8_s, vc8_s, vs8_s,
                                    d_rel_prep, ly.d_rel_proj, nullptr, nullptr,
                                    d_part_o, d_part_ml, nullptr,
                                    grow0, mc, p0 + m0, ring_s, sl_arg, attn_scale, st);
                                // Phase 2: 2-stage cp.async raw-FP8 Far-2048 + Phase-1 fold + VirtTok + Sink + Gate -> d_att_out
                                dim3 gfar(mc, KV_HEADS, 1);
                                ink_dsa_attn_fp8_far_v2<<<gfar, 64, 0, st>>>(
                                    d_q_prep, kc8_s, ks8_s, vc8_s, vs8_s,
                                    d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                    ksum_s, vsum_s, d_att_out,
                                    grow0, ring_s, blks_s, cfg.dsa_topk, sl_arg, attn_scale, cfg.dsa_virt_c);
                            }
                            m0 += mc;
                        }
                        }
                        seg_r0 += nr;
                    }
                } else {
                    // Fallback BF16 KV + DSA prefill micro-tiled per-segment over dsa_m_tile + Transposed Score v2!
                    int seg_r0 = 0;
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const int p0 = seg_pos0[s];
                        const int nr = seg_nrows[s];
                        const __nv_fp8_e4m3* idx_k_sl = dsa_enabled ? (d_dsa_idx_k[g] + static_cast<size_t>(sl) * dsa_idx_k_slot_elems) : nullptr;
                        const half* idx_ks_sl = dsa_enabled ? (d_dsa_idx_ks[g] + static_cast<size_t>(sl) * glob_slot_sf_elems) : nullptr;
                        for (int m0 = 0; m0 < nr; m0 += dsa_m_tile) {
                            const int mc = std::min(dsa_m_tile, nr - m0);
                            const int grow0 = seg_r0 + m0;
                            const int tile_pos_hi = p0 + m0 + mc - 1;
                            const bool need_dsa = dsa_enabled && (tile_pos_hi >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
                            if (need_dsa) {
                                const int max_far_hi = tile_pos_hi - kDsaWLocal;
                                const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                                const int k_blk = 2048;
                                const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                                dim3 gsc(n_kblk, KV_HEADS, (mc + 31) / 32);
                                ink_dsa_score_fp8_tc_v2<<<gsc, 256, 0, st>>>(
                                    d_dsa_idx_q, d_dsa_idx_qs, idx_k_sl, idx_ks_sl,
                                    d_dsa_qb[g], d_rpos, d_dsa_scores,
                                    grow0, mc, ring, k_blk, max_far_hi, ring);
                                dim3 gtk(mc, KV_HEADS, 1);
                                ink_dsa_topk_hist<<<gtk, 256, 0, st>>>(d_dsa_scores, d_rpos, d_dsa_topk, grow0, ring, cfg.dsa_topk);
                            }
                            dim3 gatt(mc, KV_HEADS, 1);
                            if (cfg.kv_fp8) {
                                ink_dsa_attn_prefill_tc<true><<<gatt, 128, 0, st>>>(
                                    d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                    dsa_enabled ? d_dsa_ksum[g] : nullptr, dsa_enabled ? d_dsa_vsum[g] : nullptr,
                                    d_att_out, grow0, ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, attn_scale, cfg.dsa_virt_c, rslot_ptr);
                            } else {
                                ink_dsa_attn_prefill_tc<false><<<gatt, 128, 0, st>>>(
                                    d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                    dsa_enabled ? d_dsa_ksum[g] : nullptr, dsa_enabled ? d_dsa_vsum[g] : nullptr,
                                    d_att_out, grow0, ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, attn_scale, cfg.dsa_virt_c, rslot_ptr);
                            }
                        }
                        seg_r0 += nr;
                    }
                }
            }
        }
        add_ms(prof.attn_ms, ta);

        // 2e. Output proj + optional LoRA(o) + attn_sconv + AttnRes boundary update
        auto td2 = tic();
        linear_forward(ly.wo, d_att_out, rows, d_attn_dense, false, st);
        if (lora.active && lora.rank > 0) {
            const bool graph_safe = (rows <= MTP_BLOCK);
            if (graph_safe || lora.has_proj[l][kLoraO]) {
                ink_lora_residual_add(cublas, d_att_out, lora.d_A[l][kLoraO], lora.d_B[l][kLoraO], d_attn_dense,
                                      lora.d_h_tmp, lora.scale_ptr(l, kLoraO), lora.h_scales[l][kLoraO],
                                      rows, H, Q_DIM, lora.rank, st, lora.max_rows_cap);
            }
        }
        if (is_b5_pass2 && loop_b5.p2_rank > 0) {
            const bool graph_safe = (rows <= MTP_BLOCK);
            if (graph_safe || loop_b5.has_p2_proj[b5_li][1]) {
                ink_lora_residual_add(cublas, d_att_out, loop_b5.d_p2_A[b5_li][1], loop_b5.d_p2_B[b5_li][1], d_attn_dense,
                                      loop_b5.d_p2_h_tmp, loop_b5.p2_scale_ptr(b5_li, 1), loop_b5.h_p2_scales[b5_li][1],
                                      rows, H, Q_DIM, loop_b5.p2_rank, st, loop_b5.rows_cap);
            }
        }
        add_ms(prof.dense_ms, td2);
        if (rows <= MTP_BLOCK) l2_prefetch_end(l, false, st);

        auto tc2 = tic();
        // Fused hoisted-weight attn_sconv + AttnRes partial update (mode=1, 100% bit-identical to tf_ink2_conv!)
        if (ly.is_boundary) {
            if (use_block_prenorm) {
                ink_commit_block_rrs<<<rows, 576, 0, st>>>(
                    d_p,
                    d_blocks + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows * H,
                    d_block_rrs + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows,
                    rows);
            } else {
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    d_blocks + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows * H,
                    d_p, static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
            }
            if (b5_p1_snap && l == LoopB5State::kLStart) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    loop_b5.d_prelude_blk,
                    d_blocks + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows * H,
                    static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
                if (use_block_prenorm) {
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        loop_b5.d_prelude_rrs,
                        d_block_rrs + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows,
                        static_cast<size_t>(rows) * sizeof(float), cudaMemcpyDeviceToDevice, st));
                }
            }
        }
        const bool b5_async_active = env_b5_async_p1 && (rows > LoopB5State::kFastP1Rows) && !loop_b5.use_vram_pack(rows);
        if (b5_p1_snap) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                loop_b5.d_conv_a_pre[b5_li], d_conv_a[l],
                static_cast<size_t>(num_slots) * 3ull * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
            loop_b5.snapshot_p1_attn(b5_li, d_attn_dense, rows, st, b5_async_active ? d2h_stream : nullptr);
        }
        if (is_b5_pass2) {
            const uint16_t* p1_attn_ptr = loop_b5.stage_p1_attn(b5_li, rows, st);
            if (b5_p2_sparse) {
                dim3 gca((H + 255) / 256, rows, 1);
                ink_conv_static_pass2_ro_sparse<true, 1><<<gca, 256, 0, st>>>(
                    d_attn_dense, loop_b5.d_conv_a_pre[b5_li], p1_attn_ptr,
                    ly.d_attn_sconv_w, ly.is_boundary ? nullptr : d_p, d_partial, nullptr,
                    loop_b5.d_sparse_rows, static_cast<long long>(3 * H), 0, H, rows);
            } else if (multi_slot) {
                dim3 gca((H + 255) / 256, n_batch_segs, (max_seg_rows + 31) / 32);
                ink_conv_static_pass2_ro_batched<true, 1><<<gca, 256, 0, st>>>(
                    d_attn_dense, loop_b5.d_conv_a_pre[b5_li], p1_attn_ptr,
                    ly.d_attn_sconv_w, ly.is_boundary ? nullptr : d_p, d_partial, nullptr,
                    d_conv_segs, static_cast<long long>(3 * H), 0, H);
            } else {
                dim3 gca((H + 255) / 256, 1, (rows + 31) / 32);
                ink_conv_static_pass2_ro<true, 1><<<gca, 256, 0, st>>>(
                    d_attn_dense, loop_b5.d_conv_a_pre[b5_li], p1_attn_ptr,
                    ly.d_attn_sconv_w, ly.is_boundary ? nullptr : d_p, d_partial, nullptr,
                    0, H, rows);
            }
            if (b5_async_active) {
                loop_b5.mark_p2_stage_free(st);
            }
        } else if (multi_slot) {
            dim3 gca((H + 255) / 256, n_batch_segs, (max_seg_rows + 31) / 32);
            ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gca, dim3(256), 0, st,
                ink_conv_static_batched<true, 1>,
                (const void*)d_attn_dense, d_conv_a[l], (const uint16_t*)ly.d_attn_sconv_w,
                (const uint16_t*)(ly.is_boundary ? nullptr : d_p), d_partial, (uint16_t*)nullptr,
                capture_conv_hist ? d_conv_a_hist[l] : (float*)nullptr,
                (const int4*)d_conv_segs, static_cast<long long>(3 * H), 0, H);
        } else {
            dim3 gca((H + 255) / 256, 1, (rows + 31) / 32);
            ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gca, dim3(256), 0, st, ink_conv_static_fast<true, 1, false>,
                (const void*)d_attn_dense, d_conv_a[l], (const uint16_t*)ly.d_attn_sconv_w,
                (const uint16_t*)(ly.is_boundary ? nullptr : d_p), d_partial, (uint16_t*)nullptr,
                capture_conv_hist ? d_conv_a_hist[l] : (float*)nullptr, 0, H, rows, (const uint16_t*)nullptr);
        }

        // Pre-MLP AttnRes + RMSNorm
        int mlp_nblk = ly.blocks_in + (ly.is_boundary ? 1 : 0);
        InkMixArgs mma{};
        for (int b = 0; b < mlp_nblk; ++b) mma.blocks[b] = d_blocks + static_cast<size_t>(b) * cfg.max_batch_rows * H;
        mma.partial = d_partial;
        mma.partial_bf16 = 0;  // fp32 partial!
        mma.query = ly.d_mlp_q;
        mma.n_blocks = mlp_nblk;
        mma.nq = 1;
        mma.norm[0] = ly.d_mlp_norm;
        mma.out = d_mlp_normed;
        mma.rows = rows;
        mma.C = H;
        mma.eps = 1e-6f;
        run_mix_fast(mma, wide_mix);
        add_ms(prof.sconv_ar_ms, tc2);

        // 2f. MoE Router (Top-K: 8 default or 6 with grafted shared experts)
        auto tr = tic();
        if (rows >= 32) {
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kNumExperts, rows, H, &alpha,
                ly.d_router_w, CUDA_R_16BF, H,
                d_mlp_normed, CUDA_R_16BF, H, &beta,
                d_router_scores, CUDA_R_32F, kNumExperts,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (k_eff == 6) ink_topk_fast<true, 6><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
            else            ink_topk_fast<true, 8><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
        } else if (rows <= 4) {
            launch_ink_rowdot_fast(d_mlp_normed, ly.d_router_w, d_router_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, st);
            if (k_eff == 6) ink_topk_fast<false, 6><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
            else            ink_topk_fast<false, 8><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
        } else if (rows <= 8) {
            ink_launch_pdl(ink_env_pdl_enabled(), dim3(kNumExperts / 16, 8, 1), dim3(128), 0, st, ink_router_tc_sk_m8<8, 4>, (const uint16_t*)d_mlp_normed, (const uint16_t*)ly.d_router_w, d_router_scores, rows, kNumExperts, H);
            if (k_eff == 6) ink_launch_pdl(ink_env_pdl_enabled(), dim3((rows + 7) / 8), dim3(256), 0, st, ink_topk_reduce_sk_fast<8, 6>, (const float*)d_router_scores, (const float*)ly.d_router_bias, d_pick, d_wts, rows, r_scale);
            else            ink_launch_pdl(ink_env_pdl_enabled(), dim3((rows + 7) / 8), dim3(256), 0, st, ink_topk_reduce_sk_fast<8, 8>, (const float*)d_router_scores, (const float*)ly.d_router_bias, d_pick, d_wts, rows, r_scale);
        } else {
            launch_ink2_rowdot(d_mlp_normed, ly.d_router_w, d_router_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, st);
            if (k_eff == 6) ink_topk_fast<false, 6><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
            else            ink_topk_fast<false, 8><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, r_scale);
        }
        add_ms(prof.router_ms, tr);
        }; // end run_layer_front

        // Step B: Replay CUDA Graph (or direct launch) for 2a..2f (~350-450 us GPU work on `st`!)
        if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][0], st));
        if (use_graph) {
            const bool is_dsa_active = ly.is_global && dsa_enabled && (pos_hi_g >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
            const bool custom_global_dense = ly.is_global && (dsa_enabled || cfg.kv_fp8) && !is_dsa_active;
            const int eff_dyn_z = custom_global_dense ? 0 : dyn_z_g;
            const bool shadow_paging = ly.is_global && shadow_kv_active && !shadow_kv.is_all_resident(l / 6);
            uint64_t gkey = (static_cast<uint64_t>(shared_experts.active ? 1 : 0) << 63) |
                            (static_cast<uint64_t>(active_kv_bank & 1) << 62) |
                            (static_cast<uint64_t>(shadow_paging ? 1 : 0) << 61) |
                            (static_cast<uint64_t>(is_b5_pass2 ? 1 : 0) << 60) |
                            (static_cast<uint64_t>(b5_p1_snap ? 1 : 0) << 59) |
                            (static_cast<uint64_t>(b5_p2_sparse ? 1 : 0) << 58) |
                            (static_cast<uint64_t>(lora.active ? lora.rank : 0) << 52) |
                            (static_cast<uint64_t>(l) << 46) |
                            (static_cast<uint64_t>(rows) << 42) |
                            (static_cast<uint64_t>(n_batch_segs) << 38) |
                            (static_cast<uint64_t>(multi_slot ? 1 : 0) << 37) |
                            (static_cast<uint64_t>(capture_conv_hist ? 1 : 0) << 36) |
                            (static_cast<uint64_t>(capture_taps ? 1 : 0) << 35) |
                            (static_cast<uint64_t>(is_dsa_active ? 1 : 0) << 34) |
                            (static_cast<uint64_t>(cfg.l2_prefetch & 3) << 32) |
                            (static_cast<uint64_t>(is_b5_pass2 ? (loop_b5.p2_rank & 0x3F) : 0) << 16) |
                            static_cast<uint64_t>(eff_dyn_z & 0xFFFF);
            auto git = layer_graph_cache.find(gkey);
            if (git == layer_graph_cache.end()) {
                if (layer_graph_cache.size() >= 2048) {
                    for (auto& kv : layer_graph_cache) if (kv.second) cudaGraphExecDestroy(kv.second);
                    layer_graph_cache.clear();
                }
                cudaGraph_t gr = nullptr;
                INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                bool cap_ended = false;
                try {
                    run_layer_front();
                    INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                    cap_ended = true;
                } catch (...) {
                    if (!cap_ended) {
                        cudaGraph_t bad_gr = nullptr;
                        cudaStreamEndCapture(st, &bad_gr);
                        if (bad_gr) cudaGraphDestroy(bad_gr);
                        cudaGetLastError();
                    }
                    throw;
                }
                cudaGraphExec_t exec = nullptr;
                cudaError_t ierr = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                if (ierr == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    for (auto& kv : layer_graph_cache) if (kv.second) cudaGraphExecDestroy(kv.second);
                    layer_graph_cache.clear();
                    ierr = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                }
                INKD_CUDA_CHECK(cudaGraphDestroy(gr));
                if (ierr == cudaSuccess && exec != nullptr) {
                    git = layer_graph_cache.emplace(gkey, exec).first;
                    INKD_CUDA_CHECK(cudaGraphLaunch(git->second, st));
                } else {
                    cudaGetLastError();
                    run_layer_front();
                }
            } else {
                INKD_CUDA_CHECK(cudaGraphLaunch(git->second, st));
            }
        } else {
            run_layer_front();
        }
        if (shadow_hoist_write) {
            shadow_kv.mirror_written_pages_async(l / 6, seg_pos0[0], seg_pos0[0] + rows - 1, /*flush_partial=*/false, st, d2h_stream);
        }
        if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][1], st));
        if (skip_l47_now || lm_front_only) return;

        // Step C: While GPU is busy executing the 2a..2f CUDA Graph (~350-450 us), CPU spin-waits ~15 us on `la_d2h_ev`
        // and submits speculative lookahead prefetches into 2-slot ping-pong slot `l & 1`!
        const int dec_slot = l & 1;
        cudaEvent_t down_ev_cur = (dec_slot == 0) ? down_done_ev : down_done_ev_alt;
        cudaEvent_t down_ev_alt = (dec_slot == 0) ? down_done_ev_alt : down_done_ev;
        cudaEvent_t promo_ev_cur = promo_done_ev[dec_slot];
        cudaEvent_t promo_ev_alt = promo_done_ev[dec_slot ^ 1];
        if (do_lookahead) {
            expert_store.spin_wait_event(la_d2h_ev, cfg.moe_spin_us);
            expert_store.start_lookahead_prefetch(
                l, h_la_pick_pin, P, cfg.lookahead_max,
                copy_stream, copy_stream2, down_ev_cur, dec_slot, promo_ev_cur);
        }

        // 2g+2h. Zero-bubble rot_in + GPU-launched VRAM MoE overlap + 2-Slot Ping-Pong Decode Stage + 1CE gu->dn + Async Promo!
        auto tst = tic();
        auto& le = expert_store.layers[l];
        const bool use_prompt_moe = (rows > MTP_BLOCK);
        auto run_shared_expert = [&]() {
            if (!shared_experts.active) return;
            const auto& guw = shared_experts.gu_proj[l];
            const auto& dnw = shared_experts.down_proj[l];
            // Zero-VRAM full-chunk prefill path: reuse idle Overlay B `d_ex_x0` (disjoint from `d_dequant_tmp`!)
            // On Blackwell sm_120a, dequant NVFP4 -> native MXFP8 (624 TFLOPS!) inside unused tail of `d_dequant_tmp`!
            if (use_prompt_moe && rows > shared_experts.scratch_tile_rows) {
                const size_t gu_el = static_cast<size_t>(rows) * (2 * kInter);
                const size_t mid_el = static_cast<size_t>(rows) * kInter;
                const size_t need_bytes = (gu_el + mid_el) * sizeof(uint16_t);
                const uint8_t* x0_b = reinterpret_cast<const uint8_t*>(d_ex_x0);
                const uint8_t* deq_b = reinterpret_cast<const uint8_t*>(d_dequant_tmp);
                const bool disjoint_ok = (d_dequant_tmp == nullptr) || (x0_b + need_bytes <= deq_b);
                if (disjoint_ok) {
                    uint16_t* sh_gu_full = reinterpret_cast<uint16_t*>(d_ex_x0);
                    uint16_t* sh_mid_full = sh_gu_full + gu_el;
                    const bool try_mxfp8 = (guw.fmt == DenseFormat::NVFP4) && (dnw.fmt == DenseFormat::NVFP4) &&
                                           (rows >= 16) && (d_x_fp8 != nullptr) && (d_x_mxfp8_s != nullptr) &&
                                           ((guw.K & 31) == 0) && ((guw.N & 127) == 0) &&
                                           ((dnw.K & 31) == 0) && ((dnw.N & 127) == 0);
                    if (try_mxfp8) {
                        auto al256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
                        const uint8_t* arena_end = d_shared_arena + shared_arena_bytes;
                        uint8_t* w_base = d_x_mxfp8_s + al256(ink_mxfp8_scale_bytes(cfg.max_batch_rows, Q_DIM));
                        const size_t gu_w_fp8_b = al256(static_cast<size_t>(guw.N) * guw.K);
                        const size_t gu_w_sf_b  = al256(ink_mxfp8_scale_bytes(guw.N, guw.K));
                        const size_t dn_w_fp8_b = al256(static_cast<size_t>(dnw.N) * dnw.K);
                        const size_t dn_w_sf_b  = al256(ink_mxfp8_scale_bytes(dnw.N, dnw.K));
                        const size_t max_w_need = std::max(gu_w_fp8_b + gu_w_sf_b, dn_w_fp8_b + dn_w_sf_b);
                        if (w_base + max_w_need <= arena_end) {
                            const int Mpad = (rows + 127) & ~127;
                            __nv_fp8_e4m3* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w_base);
                            // 1) Quantize d_mlp_normed -> MXFP8 + dequant gu_proj NVFP4 -> MXFP8 + 624 TFLOPS GEMM
                            dim3 qg(((H >> 3) + 255) / 256, Mpad, 1);
                            ink_quantize_mxfp8_2d_v2<<<qg, 256, 0, st>>>(d_mlp_normed, d_x_fp8, d_x_mxfp8_s, rows, H);
                            uint8_t* gu_w_sf = w_base + gu_w_fp8_b;
                            dim3 dg_gu((guw.N + 127) & ~127, ((guw.K >> 5) + 127) / 128, 1);
                            ink_dequant_nvfp4_to_mxfp8<<<dg_gu, 128, 0, st>>>(
                                guw.d_nvfp4_q, guw.d_nvfp4_s, guw.d_nvfp4_g, w_fp8, gu_w_sf, guw.N, guw.K);
                            LinearWeight gu_mx{};
                            gu_mx.N = guw.N; gu_mx.K = guw.K; gu_mx.d_fp8 = w_fp8; gu_mx.d_mxfp8_s = gu_w_sf;
                            mxfp8_gemm_lt_raw(gu_mx, d_x_fp8, d_x_mxfp8_s, rows, sh_gu_full, st);
                            // 2) Fused softcap-SwiGLU -> direct MXFP8 + dequant down_proj NVFP4 -> MXFP8 + 624 TFLOPS GEMM
                            dim3 gsw(((kInter >> 3) + 255) / 256, Mpad, 1);
                            ink_swiglu_softcap_bf16_to_mxfp8<<<gsw, 256, 0, st>>>(
                                sh_gu_full, d_x_fp8, d_x_mxfp8_s, rows, kInter, 4.0f, 25.0f);
                            uint8_t* dn_w_sf = w_base + dn_w_fp8_b;
                            dim3 dg_dn((dnw.N + 127) & ~127, ((dnw.K >> 5) + 127) / 128, 1);
                            ink_dequant_nvfp4_to_mxfp8<<<dg_dn, 128, 0, st>>>(
                                dnw.d_nvfp4_q, dnw.d_nvfp4_s, dnw.d_nvfp4_g, w_fp8, dn_w_sf, dnw.N, dnw.K);
                            LinearWeight dn_mx{};
                            dn_mx.N = dnw.N; dn_mx.K = dnw.K; dn_mx.d_fp8 = w_fp8; dn_mx.d_mxfp8_s = dn_w_sf;
                            mxfp8_gemm_lt_raw(dn_mx, d_x_fp8, d_x_mxfp8_s, rows, shared_experts.d_sh_out, st);
                            return;
                        }
                    }
                    linear_forward(guw, d_mlp_normed, rows, sh_gu_full, /*out_f32=*/false, st);
                    ink_swiglu_softcap_bf16<<<static_cast<unsigned int>((mid_el + 255) / 256), 256, 0, st>>>(
                        sh_gu_full, sh_mid_full, rows, kInter, 4.0f, 25.0f);
                    linear_forward(dnw, sh_mid_full, rows, shared_experts.d_sh_out, /*out_f32=*/false, st);
                    return;
                }
            }
            const int tile = shared_experts.scratch_tile_rows;
            for (int r0 = 0; r0 < rows; r0 += tile) {
                const int rc = std::min(tile, rows - r0);
                const uint16_t* x_in = d_mlp_normed + static_cast<size_t>(r0) * H;
                uint16_t* y_out = shared_experts.d_sh_out + static_cast<size_t>(r0) * H;
                if (guw.fmt == DenseFormat::NVFP4 && rc == 1) {
                    ink_nvfp4_gemv_m1_glu<1><<<(kInter + 3) / 4, 128, 0, st>>>(
                        x_in, guw.d_nvfp4_q, guw.d_nvfp4_s, guw.d_nvfp4_g,
                        shared_experts.d_sh_mid, kInter, H, 4.0f, 25.0f);
                    linear_forward(dnw, shared_experts.d_sh_mid, rc, y_out, /*out_f32=*/false, st);
                } else if (guw.fmt == DenseFormat::NVFP4 && rc >= 2 && rc <= 8 && ((guw.K & 127) == 0)) {
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3((kInter + 7) / 8), dim3(256), 0, st,
                        ink_nvfp4_tc_m8_k128_pf_glu<1, 8, 3>,
                        x_in, guw.d_nvfp4_q, guw.d_nvfp4_s, guw.d_nvfp4_g,
                        shared_experts.d_sh_mid, rc, kInter, H, 4.0f, 25.0f);
                    if (dnw.fmt == DenseFormat::NVFP4 && ((dnw.K & 127) == 0)) {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3((dnw.N + 15) / 16), dim3(256), 0, st,
                            ink_nvfp4_tc_m8_k128_pf<8, 3>,
                            (const uint16_t*)shared_experts.d_sh_mid, dnw.d_nvfp4_q, dnw.d_nvfp4_s, dnw.d_nvfp4_g,
                            (void*)y_out, rc, dnw.N, dnw.K, 0);
                    } else {
                        linear_forward(dnw, shared_experts.d_sh_mid, rc, y_out, /*out_f32=*/false, st);
                    }
                } else {
                    linear_forward(guw, x_in, rc, shared_experts.d_sh_gu, /*out_f32=*/false, st);
                    const size_t sh_mid_n = static_cast<size_t>(rc) * kInter;
                    ink_swiglu_softcap_bf16<<<static_cast<unsigned int>((sh_mid_n + 255) / 256), 256, 0, st>>>(
                        shared_experts.d_sh_gu, shared_experts.d_sh_mid, rc, kInter, 4.0f, 25.0f);
                    linear_forward(dnw, shared_experts.d_sh_mid, rc, y_out, /*out_f32=*/false, st);
                }
            }
        };
        // In prefill (rows > MTP_BLOCK), run shared expert BEFORE rot_in writes Overlay B (`d_ex_x0/x1`),
        // so NVFP4/MXFP8 `linear_forward` scratch (`d_dequant_tmp`/`d_x_fp8`) NEVER overlaps any live MoE buffer!
        // (`d_mlp_normed` and `d_sh_*` all live OUTSIDE `d_shared_arena`.)
        const bool h1_can_cut = do_h1 && (rows > 1) && !(loop_b5.active && in_b5_block);
        // For large prefill (rows >= 256): record pick_ready_ev BEFORE shared_experts so CPU `stage_layer_experts`
        // overlaps 100% with GPU `run_shared_expert()`, then launch expert-sorted `launch_exl3_rot_in_wave` so
        // `prompt_gu_v2` reads 100% contiguous L2-hot X rows (`contig_x=true`, -100+ ms on 16K prefill, 0 bit diffs)!
        const bool use_contig_x = use_prompt_moe && !h1_can_cut && (rows >= 256);
        if (use_contig_x) {
            INKD_CUDA_CHECK(cudaEventRecord(pick_ready_ev, st));
        }
        if (use_prompt_moe && shared_experts.active) {
            run_shared_expert();
        }
        const bool use_gpu_route = (!use_prompt_moe) && (!h1_can_cut) && (rows <= MTP_BLOCK) && (cfg.gpu_route > 0) &&
                                   (expert_store.d_route_pkt != nullptr) && (le.d_in_vram != nullptr);
        const int sk_ex_pre = (rows <= 8) ? 4 : ((rows <= 16) ? 2 : 1);
        const bool zero_bubble_vram = use_gpu_route && cfg.overlap_experts && (rows <= 8);

        int n_vram = 0, n_ram = 0, n_vram_pairs = 0, n_ram_pairs = 0, max_bucket = 1, n_waves = 0;
        bool used_full_stage = false;
        PrefillWave waves[kMaxPrefillWaves];
        if (use_gpu_route) {
            const uint64_t rseq = ++expert_store.route_seq;
            // Launch 1-CTA route-plan on high-priority pick_stream CONCURRENTLY with rot_in on compute_stream!
            INKD_CUDA_CHECK(cudaEventRecord(pick_ready_ev, st));
            launch_exl3_rot_in(d_mlp_normed, H, d_pick, le.d_suh_g, le.d_suh_u, d_ex_x0, d_ex_x1, P, H, k_eff, kNumExperts, st);
            INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, pick_ready_ev, 0));
            INKD_CUDA_CHECK(launch_ink_gpu_route_plan_decode(
                d_pick, le.d_in_vram, P,
                expert_store.d_counts, expert_store.d_items, expert_store.d_std_members,
                expert_store.d_route_pkt, rseq, pick_stream));
            INKD_CUDA_CHECK(cudaEventRecord(pick_d2h_ev, pick_stream));
            // Guarantee GPU-written d_counts/d_items/d_std_members are visible on st right after rot_in (0 CPU wait!)
            INKD_CUDA_CHECK(cudaStreamWaitEvent(st, pick_d2h_ev, 0));
            if (zero_bubble_vram) {
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][2], st));
                // ZERO-BUBBLE VRAM MoE: launch ALL 3 VRAM MoE kernels BEFORE CPU calls spin_wait_route_pkt!
                // GPU reads exact nv/nv_pairs from d_counts[0]/d_counts[4], eliminating 100% of CPU handoff bubble!
                launch_exl3_grouped_mcg_m8(
                    le.bits_g, /*m8_mode=*/7, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u, le.d_k2_g, le.d_k2_u,
                    expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z,
                    H, kInter, P, sk_ex_pre, rows, k_eff, P, 2, /*standard=*/1, st,
                    le.codebook, le.vram_k2_mask_g);
                launch_exl3_gateup_capped_fast_dev(
                    d_ex_z, d_pick, expert_store.d_std_members, expert_store.d_counts + 4, P,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd,
                    P, kInter, sk_ex_pre, kNumExperts, 4.0f, 25.0f, st);
                launch_exl3_grouped_mcg_m8(
                    le.bits_d, /*m8_mode=*/7, d_ex_xd, d_ex_xd, le.d_tp_vram_d, le.d_tp_vram_d, le.d_k2_d, le.d_k2_d,
                    expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z_down,
                    kInter, H, P, sk_ex_pre, rows, k_eff, P, 1, /*standard=*/1, st,
                    le.codebook, le.vram_k2_mask_d);
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][3], st));
            }
            expert_store.stage_layer_experts_gpu_routed(
                l, d_pick, P, rseq, cfg.gpu_route, cfg.moe_spin_us,
                st, copy_stream, copy_stream2, d2h_stream,
                pick_d2h_ev, down_ev_cur, stage_gu_ready_ev, stage_ready_ev, d2h_evict_ev,
                wave_ready_ev, wave_aux_ev,
                cfg.enable_dyn_cache,
                n_vram, n_ram, n_vram_pairs, n_ram_pairs, max_bucket, waves, n_waves,
                dec_slot, down_ev_alt, promo_ev_cur, promo_ev_alt, &used_full_stage, /*skip_d_tp_upload=*/true,
                /*skip_dyn_step_tick=*/is_b5_pass2);
            if (layer_ev_prof && zero_bubble_vram) {
                ev_prof.nr_hist[std::min(7, n_ram)]++;
            }
        } else {
            // Record pick_ready_ev IMMEDIATELY after topk & launch fused rot_in right away so GPU works while CPU sorts d_pick!
            const int rows_before_h1 = rows;
            if (!use_contig_x) {
                INKD_CUDA_CHECK(cudaEventRecord(pick_ready_ev, st));
                launch_exl3_rot_in(d_mlp_normed, H, d_pick, le.d_suh_g, le.d_suh_u, d_ex_x0, d_ex_x1, P, H, k_eff, kNumExperts, st);
            }
            expert_store.stage_layer_experts(
                l, d_pick, P, st, copy_stream, copy_stream2, d2h_stream, pick_stream,
                pick_ready_ev, pick_d2h_ev, use_prompt_moe ? down_done_ev : down_ev_cur,
                stage_gu_ready_ev, stage_ready_ev, d2h_evict_ev,
                wave_ready_ev, wave_aux_ev,
                cfg.enable_dyn_cache, use_prompt_moe, use_prompt_moe ? 64 : 16,
                n_vram, n_ram, n_vram_pairs, n_ram_pairs, max_bucket, waves, n_waves,
                cfg.moe_spin_us,
                h1_can_cut ? &h1_state : nullptr, h1_can_cut ? &rows : nullptr,
                use_prompt_moe ? -1 : dec_slot,
                use_prompt_moe ? nullptr : down_ev_alt,
                use_prompt_moe ? nullptr : promo_ev_cur,
                use_prompt_moe ? nullptr : promo_ev_alt,
                use_prompt_moe ? nullptr : &used_full_stage,
                /*skip_d_tp_upload=*/(!use_prompt_moe),
                /*skip_dyn_step_tick=*/is_b5_pass2,
                k_eff);
            if (use_contig_x) {
                launch_exl3_rot_in_wave(
                    d_mlp_normed, H, expert_store.d_std_members, d_pick,
                    le.d_suh_g, le.d_suh_u, d_ex_x0, d_ex_x1,
                    n_vram_pairs + n_ram_pairs, H, k_eff, kNumExperts, st);
            }
            if (rows < rows_before_h1) {
                P = rows * k_eff;
                segs_h[0].n = rows;
                gsegs_h[0].n = rows;
                max_pos_hi = seg_pos0[0] + rows - 1;
                const int tile_lo = std::max(0, seg_pos0[0] - SWA_WIN + 1);
                max_swa_grid_z = (max_pos_hi / 256) - (tile_lo / 256) + 1;
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, segs_h, sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_global_segs, gsegs_h, sizeof(InkSeg), cudaMemcpyHostToDevice, st));
            }
        }
        const int sk_ex = (rows <= 8) ? 4 : ((rows <= 16) ? 2 : 1);
        const bool do_sh_dump_layer = shared_dump.active && use_prompt_moe && (k_eff == 8) && (rows > 256);

        const bool b5_async_p2_layer = is_b5_pass2 && env_b5_async_p1 && (rows > LoopB5State::kFastP1Rows) && !loop_b5.use_vram_pack(rows);
        const bool defer_b5_p2_next_pf = b5_async_p2_layer && (l < LoopB5State::kLEnd);
        if (use_prompt_moe) {
            // Deterministic d_ex_y for <=256 rows (bit-exact short prompt & parity!); fused atomicAdd down_accum for >256 rows
            const bool use_down_accum = (rows > 256);
            if (use_down_accum) {
                INKD_CUDA_CHECK(cudaMemsetAsync(d_mlp_out_f32, 0, static_cast<size_t>(rows) * H * sizeof(float), st));
            }
            const float* sh_wts_k6 = nullptr;
            float* sh_out_k6 = nullptr;
            if (do_sh_dump_layer && use_down_accum) {
                ink_make_k6_unit_wts<<<(rows + 255) / 256, 256, 0, st>>>(d_wts, shared_dump.d_wts_k6_unit, rows);
                INKD_CUDA_CHECK(cudaMemsetAsync(shared_dump.d_mlp_out_k6_f32, 0, static_cast<size_t>(rows) * H * sizeof(float), st));
                sh_wts_k6 = shared_dump.d_wts_k6_unit;
                sh_out_k6 = shared_dump.d_mlp_out_k6_f32;
            }
            auto run_vram_slice = [&](const PrefillWave& sw) {
                if (sw.item_cnt <= 0) return;
                launch_exl3_prompt_gu_v2(
                    le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u,
                    expert_store.d_items, expert_store.d_std_members,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd, H, kInter,
                    sw.off16, sw.cnt16, sw.off32, sw.cnt32, sw.off64, sw.cnt64, st, use_contig_x,
                    le.codebook, le.vram_k2_mask_g, le.d_k2_g);
                launch_exl3_prompt_down_v2(
                    le.bits_d, d_ex_xd, le.d_tp_vram_d,
                    expert_store.d_items, expert_store.d_std_members,
                    le.d_svh_d, d_wts, use_down_accum ? d_mlp_out_f32 : d_ex_y,
                    kInter, H, k_eff,
                    sw.off16, sw.cnt16, sw.off32, sw.cnt32, sw.off64, sw.cnt64,
                    use_down_accum, st, sh_wts_k6, sh_out_k6,
                    le.codebook, le.vram_k2_mask_d, le.d_k2_d);
            };
            const bool next_uses_slab_pf = shadow_kv_active && (rows >= 512) && ((l + 1) < kNumLayers) && (((l + 1) % 6) == 5) &&
                                           !shadow_kv.is_all_resident((l + 1) / 6);
            const bool want_next_pf = (!do_layer_major || (in_b5_block && l < LoopB5State::kLEnd)) && (rows >= 256) && cfg.overlap_experts && !loop_probe.active && !next_uses_slab_pf &&
                                      !(loop_b5.active && !is_b5_pass2 && l == LoopB5State::kLEnd) && (l + 1 < kNumLayers) &&
                                      !(skip_l47_tail_eff && (l + 1 == kNumLayers - 1));
            const int pf_waves = (rows >= 512) ? 2 : 1;
            const bool do_interleave = env_pf_interleave && cfg.overlap_experts && (rows >= 1024) && (n_vram > 0) && (n_waves > 0);

            if (do_interleave) {
                const auto& vw = expert_store.vram_wave;
                const bool pf_hit = expert_store.last_stage_used_pf;
                const int n_slices = std::min(n_waves, std::max(1, vw.item_cnt / 24));
                int next_slice = 0;
                if (!pf_hit && n_slices > 0) {
                    // Wave 0 was just enqueued -> overlap first VRAM slice with Wave 0 H2D immediately!
                    run_vram_slice(slice_prefill_wave(vw, next_slice++, n_slices));
                }
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[0], 0));
                add_ms(prof.expert_stage_ms, tst);

                auto te = tic();
                const int mid_slices = std::max(0, (n_slices - next_slice) - 1);
                const int mid_start = next_slice;
                for (int w = 0; w < n_waves; ++w) {
                    const int slot = w & 1;
                    if (w > 0) {
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[w], 0));
                    }
                    if (waves[w].item_cnt > 0) {
                        const auto& pw = waves[w];
                        launch_exl3_prompt_gu_v2(
                            le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u,
                            expert_store.d_items, expert_store.d_std_members,
                            le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd, H, kInter,
                            pw.off16, pw.cnt16, pw.off32, pw.cnt32, pw.off64, pw.cnt64, st, use_contig_x,
                            le.codebook, le.k2_mask_g, le.d_k2_g);
                        launch_exl3_prompt_down_v2(
                            le.bits_d, d_ex_xd, le.d_tp_d,
                            expert_store.d_items, expert_store.d_std_members,
                            le.d_svh_d, d_wts, use_down_accum ? d_mlp_out_f32 : d_ex_y,
                            kInter, H, k_eff,
                            pw.off16, pw.cnt16, pw.off32, pw.cnt32, pw.off64, pw.cnt64,
                            use_down_accum, st, sh_wts_k6, sh_out_k6,
                            le.codebook, le.k2_mask_d, le.d_k2_d);
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(wave_done_ev[slot], st));
                    if (w + 2 < n_waves) {
                        expert_store.enqueue_next_prefill_wave(
                            l, w + 2, copy_stream, copy_stream2,
                            wave_done_ev[slot], wave_ready_ev, wave_aux_ev);
                    }
                    if (w + 1 < n_waves) {
                        // Interleave VRAM MoE slice while Waves w+1/w+2 stream over PCIe5 -> 0% PCIe5 idle bubble!
                        const int target_s = mid_start + ((w + 1) * mid_slices) / std::max(1, n_waves - 1);
                        while (next_slice < target_s && next_slice < n_slices) {
                            run_vram_slice(slice_prefill_wave(vw, next_slice++, n_slices));
                        }
                    } else {
                        // Last RAM wave finished reading stage_buf -> IMMEDIATELY free stage_buf & kick off Layer l+1 prefetch
                        // BEFORE running the final VRAM slice (100% overlapped with permanent VRAM MoE!)
                        expert_store.finish_layer_promotions(l, st, d2h_evict_ev);
                        INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
                        INKD_CUDA_CHECK(cudaEventRecord(down_done_ev_alt, st));
                        if (b5_async_p2_layer) {
                            loop_b5.prestage_p2_mlp_async(b5_li, rows, copy_stream, /*wait_stage_free=*/true);
                        }
                        if (want_next_pf && !defer_b5_p2_next_pf) {
                            expert_store.start_prefill_layer_prefetch(l + 1, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, pf_waves, rows);
                        }
                        while (next_slice < n_slices) {
                            run_vram_slice(slice_prefill_wave(vw, next_slice++, n_slices));
                        }
                    }
                }
                if (!use_down_accum) {
                    dim3 gws(((H / 4) + 255) / 256, rows, 1);
                    ink_weighted_sum_f32<<<gws, 256, 0, st>>>(d_ex_y, d_wts, d_mlp_out_f32, rows, H, k_eff);
                }
                add_ms(prof.expert_compute_ms, te);
            } else {
                if (b5_async_p2_layer && n_waves == 0) {
                    loop_b5.prestage_p2_mlp_async(b5_li, rows, copy_stream, /*wait_stage_free=*/true);
                }
                if (n_vram > 0) {
                    if (!cfg.overlap_experts && n_waves > 0) {
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[std::min(2, n_waves) - 1], 0));
                    }
                    // Run ALL VRAM prefill MoE via 3-tier EXL3 Prompt v2 + contiguous L2-hot Xd concurrently while Wave 0 DMAs!
                    run_vram_slice(expert_store.vram_wave);
                }
                if (n_waves > 0) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[0], 0));
                }
                add_ms(prof.expert_stage_ms, tst);

                auto te = tic();
                for (int w = 0; w < n_waves; ++w) {
                    const int slot = w & 1;
                    if (w > 0) {
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[w], 0));
                    }
                    if (waves[w].item_cnt > 0) {
                        const auto& pw = waves[w];
                        launch_exl3_prompt_gu_v2(
                            le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u,
                            expert_store.d_items, expert_store.d_std_members,
                            le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd, H, kInter,
                            pw.off16, pw.cnt16, pw.off32, pw.cnt32, pw.off64, pw.cnt64, st, use_contig_x,
                            le.codebook, le.k2_mask_g, le.d_k2_g);
                        launch_exl3_prompt_down_v2(
                            le.bits_d, d_ex_xd, le.d_tp_d,
                            expert_store.d_items, expert_store.d_std_members,
                            le.d_svh_d, d_wts, use_down_accum ? d_mlp_out_f32 : d_ex_y,
                            kInter, H, k_eff,
                            pw.off16, pw.cnt16, pw.off32, pw.cnt32, pw.off64, pw.cnt64,
                            use_down_accum, st, sh_wts_k6, sh_out_k6,
                            le.codebook, le.k2_mask_d, le.d_k2_d);
                    }
                    INKD_CUDA_CHECK(cudaEventRecord(wave_done_ev[slot], st));
                    if (w + 2 < n_waves) {
                        expert_store.enqueue_next_prefill_wave(
                            l, w + 2, copy_stream, copy_stream2,
                            wave_done_ev[slot], wave_ready_ev, wave_aux_ev);
                    }
                }
                if (n_ram > 0 || n_waves > 0) {
                    expert_store.finish_layer_promotions(l, st, d2h_evict_ev);
                    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
                    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev_alt, st));
                }
                if (b5_async_p2_layer && n_waves > 0) {
                    loop_b5.prestage_p2_mlp_async(b5_li, rows, copy_stream, /*wait_stage_free=*/true);
                }
                if (want_next_pf && !defer_b5_p2_next_pf) {
                    expert_store.start_prefill_layer_prefetch(l + 1, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, pf_waves, rows);
                }
                if (!use_down_accum) {
                    dim3 gws(((H / 4) + 255) / 256, rows, 1);
                    ink_weighted_sum_f32<<<gws, 256, 0, st>>>(d_ex_y, d_wts, d_mlp_out_f32, rows, H, k_eff);
                }
                add_ms(prof.expert_compute_ms, te);
            }
            // Fuse shared_experts BF16 add directly into post-MLP conv (and b5_p1_snap) whenever !do_sh_dump_layer && !multi_slot && !b5_p2_sparse!
            const bool fuse_sh_into_conv = shared_experts.active && !do_sh_dump_layer && !multi_slot && !b5_p2_sparse;
            if (shared_experts.active && !fuse_sh_into_conv) {
                const size_t n_el = static_cast<size_t>(rows) * H;
                ink_add_bf16_to_f32<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(
                    shared_experts.d_sh_out, d_mlp_out_f32, n_el);
            }
            if (do_sh_dump_layer && use_down_accum) {
                std::vector<int> sel;
                sel.reserve(rows / std::max(1, shared_dump.stride) + 2);
                for (int r = 0; r < rows; ++r) {
                    const int pos = seg_pos0[0] + r;
                    if (((pos + shared_dump.doc_idx * 3 + (is_b5_pass2 ? 1 : 0)) % shared_dump.stride) == 0) {
                        sel.push_back(r);
                    }
                }
                if (!sel.empty()) {
                    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                    std::vector<uint16_t> h_x(static_cast<size_t>(rows) * H);
                    std::vector<float> h_y8(static_cast<size_t>(rows) * H);
                    std::vector<float> h_y6(static_cast<size_t>(rows) * H);
                    INKD_CUDA_CHECK(cudaMemcpy(h_x.data(), d_mlp_normed, h_x.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    INKD_CUDA_CHECK(cudaMemcpy(h_y8.data(), d_mlp_out_f32, h_y8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    INKD_CUDA_CHECK(cudaMemcpy(h_y6.data(), shared_dump.d_mlp_out_k6_f32, h_y6.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    const size_t nsel = sel.size();
                    std::vector<uint16_t> bx(nsel * H), b8(nsel * H), b6(nsel * H);
                    auto f2bf = [](float v) -> uint16_t {
                        uint32_t u;
                        std::memcpy(&u, &v, 4);
                        uint32_t lsb = (u >> 16) & 1u;
                        u += 0x7FFFu + lsb;
                        return static_cast<uint16_t>(u >> 16);
                    };
                    for (size_t i = 0; i < nsel; ++i) {
                        const size_t r = static_cast<size_t>(sel[i]);
                        std::memcpy(bx.data() + i * H, h_x.data() + r * H, static_cast<size_t>(H) * sizeof(uint16_t));
                        for (int c = 0; c < H; ++c) {
                            b8[i * H + c] = f2bf(h_y8[r * H + c]);
                            b6[i * H + c] = f2bf(h_y6[r * H + c]);
                        }
                    }
                    auto append_bf = [&](const char* tag, const std::vector<uint16_t>& buf) {
                        char pbuf[512];
                        snprintf(pbuf, sizeof(pbuf), "%s/%s_l%02d.bf16", shared_dump.out_dir.c_str(), tag, l);
                        FILE* fp = fopen(pbuf, "ab");
                        if (!fp) throw std::runtime_error(std::string("Failed to open ") + pbuf);
                        fwrite(buf.data(), sizeof(uint16_t), buf.size(), fp);
                        fclose(fp);
                    };
                    append_bf("x", bx);
                    append_bf("y8", b8);
                    append_bf("y6u", b6);
                    shared_dump.dumped_rows[l] += nsel;
                }
            }
        } else {
            const bool use_m8_exl3 = (rows <= 8) && (max_bucket <= 8);
            const int m8_mode = 7;
            if (!zero_bubble_vram) {
                if (layer_ev_prof) {
                    INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][2], st));
                    ev_prof.nr_hist[std::min(7, n_ram)]++;
                }
                if (!cfg.overlap_experts && n_ram > 0) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_ready_ev, 0));
                }
                if (n_vram > 0) {
                    if (use_m8_exl3) {
                        launch_exl3_grouped_mcg_m8(
                            le.bits_g, m8_mode, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u, le.d_k2_g, le.d_k2_u,
                            expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z,
                            H, kInter, P, sk_ex, max_bucket, k_eff, n_vram, 2, /*standard=*/1, st,
                            le.codebook, le.vram_k2_mask_g);
                    } else {
                        launch_exl3_grouped_mcg(
                            le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u, le.d_k2_g, le.d_k2_u,
                            expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z,
                            H, kInter, P, sk_ex, max_bucket, k_eff, n_vram, 2, /*standard=*/1, st,
                            le.codebook, le.vram_k2_mask_g);
                    }
                    launch_exl3_gateup_capped_fast(
                        d_ex_z, d_pick, expert_store.d_std_members, n_vram_pairs,
                        le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd,
                        P, kInter, sk_ex, kNumExperts, 4.0f, 25.0f, st);
                    if (use_m8_exl3) {
                        launch_exl3_grouped_mcg_m8(
                            le.bits_d, m8_mode, d_ex_xd, d_ex_xd, le.d_tp_vram_d, le.d_tp_vram_d, le.d_k2_d, le.d_k2_d,
                            expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z_down,
                            kInter, H, P, sk_ex, max_bucket, k_eff, n_vram, 1, /*standard=*/1, st,
                            le.codebook, le.vram_k2_mask_d);
                    } else {
                        launch_exl3_grouped_mcg(
                            le.bits_d, d_ex_xd, d_ex_xd, le.d_tp_vram_d, le.d_tp_vram_d, le.d_k2_d, le.d_k2_d,
                            expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z_down,
                            kInter, H, P, sk_ex, max_bucket, k_eff, n_vram, 1, /*standard=*/1, st,
                            le.codebook, le.vram_k2_mask_d);
                    }
                }
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][3], st));
            }
            // Overlap dense NVFP4/MXFP8 Shared Expert compute with cold-RAM expert PCIe DMA -> 0.0 ms wall-clock!
            if (shared_experts.active) {
                run_shared_expert();
            }
            // Gate D2H SLRU eviction AFTER critical-path H2D completes (eliminates +50% H2D slowdown on swap layers!)
            expert_store.start_layer_evictions(l, d2h_stream, d2h_evict_ev, (n_ram > 0) ? stage_ready_ev : nullptr);
            if (n_ram > 0) {
                // Patch only the nr active RAM expert pointers in 1 warp (<1 us, 0 H2D DMA on copy_stream!)
                if (expert_store.last_ram_tp_patch.count > 0) {
                    launch_ink_patch_ram_tp(le.d_tp_g, le.d_tp_u, le.d_tp_d, expert_store.last_ram_tp_patch, st);
                }
                // ds41d Change 142 Split Upload: start RAM gate+up + capped SwiGLU as soon as gate+up lands (while down is still DMAing!)
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_gu_ready_ev, 0));
            }
            if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][4], st));
            add_ms(prof.expert_stage_ms, tst);

            auto te = tic();
            const bool pf_next_front = (rows <= MTP_BLOCK) && !loop_probe.active &&
                                       !(loop_b5.active && !is_b5_pass2 && l == LoopB5State::kLEnd) && (l + 1 < kNumLayers);
            if (n_ram > 0) {
                const int sk_ram_gu = sk_ex;
                if (use_m8_exl3) {
                    launch_exl3_grouped_mcg_m8(
                        le.bits_g, m8_mode, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u, le.d_k2_g, le.d_k2_u,
                        expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z,
                        H, kInter, P, sk_ram_gu, max_bucket, k_eff, n_ram, 2, /*standard=*/1, st,
                        le.codebook, le.k2_mask_g);
                } else {
                    launch_exl3_grouped_mcg(
                        le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u, le.d_k2_g, le.d_k2_u,
                        expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z,
                        H, kInter, P, sk_ram_gu, max_bucket, k_eff, n_ram, 2, /*standard=*/1, st,
                        le.codebook, le.k2_mask_g);
                }
                launch_exl3_gateup_capped_fast(
                    d_ex_z, d_pick, expert_store.d_std_members + n_vram_pairs, n_ram_pairs,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd,
                    P, kInter, sk_ram_gu, kNumExperts, 4.0f, 25.0f, st);
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][5], st));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_ready_ev, 0));
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][6], st));
                if (use_m8_exl3) {
                    launch_exl3_grouped_mcg_m8(
                        le.bits_d, m8_mode, d_ex_xd, d_ex_xd, le.d_tp_d, le.d_tp_d, le.d_k2_d, le.d_k2_d,
                        expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z_down,
                        kInter, H, P, sk_ex, max_bucket, k_eff, n_ram, 1, /*standard=*/1, st,
                        le.codebook, le.k2_mask_d);
                } else {
                    launch_exl3_grouped_mcg(
                        le.bits_d, d_ex_xd, d_ex_xd, le.d_tp_d, le.d_tp_d, le.d_k2_d, le.d_k2_d,
                        expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z_down,
                        kInter, H, P, sk_ex, max_bucket, k_eff, n_ram, 1, /*standard=*/1, st,
                        le.codebook, le.k2_mask_d);
                }
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][7], st));
                INKD_CUDA_CHECK(cudaEventRecord(down_ev_cur, st));
                if (used_full_stage) {
                    INKD_CUDA_CHECK(cudaEventRecord(down_ev_alt, st));
                }
                // Run D2D promotion + inline table update asynchronously on d2h_stream -> ZERO compute_stream stall!
                const bool had_swaps = (expert_store.n_pending_swaps > 0);
                expert_store.finish_layer_promotions_async(l, d2h_stream, down_ev_cur, promo_ev_cur);
                if (used_full_stage && had_swaps) {
                    INKD_CUDA_CHECK(cudaEventRecord(promo_ev_alt, d2h_stream));
                }
                if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][8], st));
            } else if (layer_ev_prof) {
                INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][5], st));
                INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][6], st));
                INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][7], st));
                INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][8], st));
            }
            // Start Layer l+1 L2 dense weight prefetch AFTER ram_dn (preserves freshly-DMA'd stage_buf in L2!)
            if (pf_next_front) l2_prefetch_front_begin(l + 1, st);
            launch_exl3_down_combine_fast(
                d_ex_z_down, d_pick, le.d_svh_d, /*y_opt=*/nullptr, d_wts, d_mlp_out_f32,
                rows, H, sk_ex, kNumExperts, k_eff, st,
                shared_experts.active ? shared_experts.d_sh_out : nullptr);
            add_ms(prof.expert_compute_ms, te);
        }

        // 2i. Fused hoisted-weight Post-MLP conv + residual into d_p (mode=2, 100% bit-identical to tf_ink2_conv!)
        auto tc3 = tic();
        const bool fuse_sh_conv_now = use_prompt_moe && shared_experts.active && !do_sh_dump_layer && !multi_slot && !b5_p2_sparse;
        const bool b5_async_mlp = env_b5_async_p1 && (rows > LoopB5State::kFastP1Rows) && !loop_b5.use_vram_pack(rows);
        if (b5_p1_snap) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                loop_b5.d_conv_m_pre[b5_li], d_conv_m[l],
                static_cast<size_t>(num_slots) * 3ull * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
            if (rows > 1) {
                const size_t n_el = static_cast<size_t>(rows) * H;
                uint16_t* p1_mlp_dst = loop_b5.p1_mlp_write_dst(b5_li, rows, b5_async_mlp ? st : nullptr);
                if (fuse_sh_conv_now) {
                    ink_f32_add_bf16_to_bf16<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(
                        d_mlp_out_f32, shared_experts.d_sh_out, p1_mlp_dst, n_el);
                } else {
                    ink_f32_to_bf16<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(
                        d_mlp_out_f32, p1_mlp_dst, n_el);
                }
                loop_b5.finish_p1_mlp_snapshot(b5_li, rows, st, b5_async_mlp ? d2h_stream : nullptr);
            }
        }
        if (is_b5_pass2) {
            const uint16_t* p1_mlp_ptr = loop_b5.stage_p1_mlp(b5_li, rows, st);
            if (b5_p2_sparse) {
                dim3 gcm((H + 255) / 256, rows, 1);
                ink_conv_static_pass2_ro_sparse<false, 2><<<gcm, 256, 0, st>>>(
                    d_mlp_out_f32, loop_b5.d_conv_m_pre[b5_li], p1_mlp_ptr,
                    ly.d_mlp_sconv_w, nullptr, d_partial, d_p,
                    loop_b5.d_sparse_rows, static_cast<long long>(3 * H), 1, H, rows);
            } else if (multi_slot) {
                dim3 gcm((H + 255) / 256, n_batch_segs, (max_seg_rows + 31) / 32);
                ink_conv_static_pass2_ro_batched<false, 2><<<gcm, 256, 0, st>>>(
                    d_mlp_out_f32, loop_b5.d_conv_m_pre[b5_li], p1_mlp_ptr,
                    ly.d_mlp_sconv_w, nullptr, d_partial, d_p,
                    d_conv_segs, static_cast<long long>(3 * H), 1, H);
            } else {
                dim3 gcm((H + 255) / 256, 1, (rows + 31) / 32);
                if (fuse_sh_conv_now) {
                    ink_conv_static_pass2_ro<false, 2, true><<<gcm, 256, 0, st>>>(
                        d_mlp_out_f32, loop_b5.d_conv_m_pre[b5_li], p1_mlp_ptr,
                        ly.d_mlp_sconv_w, nullptr, d_partial, d_p,
                        1, H, rows, shared_experts.d_sh_out);
                } else {
                    ink_conv_static_pass2_ro<false, 2, false><<<gcm, 256, 0, st>>>(
                        d_mlp_out_f32, loop_b5.d_conv_m_pre[b5_li], p1_mlp_ptr,
                        ly.d_mlp_sconv_w, nullptr, d_partial, d_p,
                        1, H, rows, nullptr);
                }
            }
            if (defer_b5_p2_next_pf) {
                // Pre-stage next Pass-2 layer's p1_attn FIRST on copy_stream before expert prefetch (0 H2D CE queue stall!)
                loop_b5.mark_p2_stage_free(st);
                loop_b5.prestage_p2_attn_async(b5_li + 1, rows, copy_stream, /*wait_stage_free=*/true);
                const bool next_uses_slab_pf = shadow_kv_active && (rows >= 512) && ((l + 1) < kNumLayers) && (((l + 1) % 6) == 5) &&
                                               !shadow_kv.is_all_resident((l + 1) / 6);
                if (use_prompt_moe && rows >= 256 && cfg.overlap_experts && !loop_probe.active && !next_uses_slab_pf && (l + 1 < kNumLayers)) {
                    const int pf_waves = (rows >= 512) ? 2 : 1;
                    expert_store.start_prefill_layer_prefetch(l + 1, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, pf_waves, rows);
                }
            }
        } else if (multi_slot) {
            dim3 gcm((H + 255) / 256, n_batch_segs, (max_seg_rows + 31) / 32);
            ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gcm, dim3(256), 0, st,
                ink_conv_static_batched<false, 2>,
                (const void*)d_mlp_out_f32, d_conv_m[l], (const uint16_t*)ly.d_mlp_sconv_w,
                (const uint16_t*)nullptr, d_partial, d_p,
                capture_conv_hist ? d_conv_m_hist[l] : (float*)nullptr,
                (const int4*)d_conv_segs, static_cast<long long>(3 * H), 1, H);
        } else {
            dim3 gcm((H + 255) / 256, 1, (rows + 31) / 32);
            if (fuse_sh_conv_now) {
                ink_conv_static_fast<false, 2, true><<<gcm, 256, 0, st>>>(
                    d_mlp_out_f32, d_conv_m[l], ly.d_mlp_sconv_w,
                    nullptr, d_partial, d_p,
                    capture_conv_hist ? d_conv_m_hist[l] : nullptr, 1, H, rows, shared_experts.d_sh_out);
            } else {
                ink_launch_pdl(ink_env_pdl_enabled() && rows <= MTP_BLOCK, gcm, dim3(256), 0, st,
                    ink_conv_static_fast<false, 2, false>,
                    (const void*)d_mlp_out_f32, d_conv_m[l], (const uint16_t*)ly.d_mlp_sconv_w,
                    (const uint16_t*)nullptr, d_partial, d_p,
                    capture_conv_hist ? d_conv_m_hist[l] : (float*)nullptr, 1, H, rows, (const uint16_t*)nullptr);
            }
        }
        add_ms(prof.sconv_ar_ms, tc3);
        if (!use_prompt_moe && rows <= MTP_BLOCK && !loop_probe.active &&
            !(loop_b5.active && !is_b5_pass2 && l == LoopB5State::kLEnd) && (l + 1 < kNumLayers)) {
            l2_prefetch_end(l + 1, true, st);
        }
        if (layer_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_l[l][9], st));
    };

    // Ensure any previous step's async d2h_stream promotions (Layers 46-47) are visible on pick_stream & compute_stream
    // (already finished during prior unembed + mtp_draft -> 0 us stall!). For prefill, also drain slot 1 & both promos!
    INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, promo_done_ev[0], 0));
    INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, promo_done_ev[1], 0));
    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[0], 0));
    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[1], 0));
    if (rows > MTP_BLOCK) {
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, down_done_ev_alt, 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev[0], 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev[1], 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, down_done_ev_alt, 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, promo_done_ev[0], 0));
        INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, promo_done_ev[1], 0));
    }

    bool loop_b5_deferred_prefill_tel = false;
    if (do_layer_major) {
        lm_slab.ensure(lm_G, H);
        const int lm_S = (lm_G + lm_sub_R - 1) / lm_sub_R;
        const int k_eff_lm = shared_experts.active ? shared_experts.k_eff : kTopK;
        auto al256 = [](size_t b) -> size_t { return (b + 255ull) & ~255ull; };
        bool sub_meta_armed = false;

        auto prepare_subchunk_meta = [&](int c, bool upload_gpu) -> int {
            if (sub_meta_armed) {
                INKD_CUDA_CHECK(cudaEventSynchronize(lm_slab.sub_meta_ev));
                sub_meta_armed = false;
            }
            const int row_off = c * lm_sub_R;
            const int rc = std::min(lm_sub_R, lm_G - row_off);
            const int p0 = lm_base_pos + row_off;
            rows = rc;
            wide_mix = (rows > 8);
            lm_pos0_buf = p0;
            lm_nrows_buf = rc;
            max_seg_rows = rc;
            max_pos_hi = p0 + rc - 1;
            const int tile_lo = std::max(0, p0 - SWA_WIN + 1);
            max_swa_grid_z = (max_pos_hi / 256) - (tile_lo / 256) + 1;
            segs_h[0]  = InkSeg{0, rc, p0, 0, 0};
            gsegs_h[0] = InkSeg{0, rc, p0, 0, 0};
            h_conv_segs_pin[0] = make_int4(0, rc, 0, p0);
            for (int r = 0; r < rc; ++r) {
                h_rpos_pin[r] = p0 + r;
                h_rseg_pin[r] = 0;
                h_rslot_pin[r] = 0;
            }
            n_tiles = (rc * (Q_HEADS / KV_HEADS) + 63) / 64;
            for (int t = 0; t < n_tiles; ++t) h_tiles_pin[t] = make_int2(0, t * 64);
            swa_tiles.clear();
            n_swa_segs = 1;
            if (rc > SWA_WIN) {
                for (int lm0 = 0; lm0 < rc; lm0 += SWA_WIN) {
                    const int mc = std::min(SWA_WIN, rc - lm0);
                    const int tidx = n_swa_segs++;
                    segs_h[tidx] = InkSeg{lm0, mc, p0 + lm0, 0, 0};
                    swa_tiles.push_back(SwaMicroTile{lm0, mc, tidx});
                }
            }
            if (upload_gpu) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_rpos, h_rpos_pin, static_cast<size_t>(rc) * sizeof(int), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_rseg, h_rseg_pin, static_cast<size_t>(rc) * sizeof(int), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_rslot, h_rslot_pin, static_cast<size_t>(rc) * sizeof(int), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, h_seg_pin, static_cast<size_t>(n_swa_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_global_segs, h_global_segs_pin, sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_segs, h_conv_segs_pin, sizeof(int4), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_tiles, h_tiles_pin, static_cast<size_t>(n_tiles) * sizeof(int2), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaEventRecord(lm_slab.sub_meta_ev, st));
                sub_meta_armed = true;
            }
            return rc;
        };

        auto load_blocks_to_gpu = [&](int c, int n_blks) {
            const int row_off = c * lm_sub_R;
            const int rc = std::min(lm_sub_R, lm_G - row_off);
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_p, lm_slab.h_buf_a + static_cast<size_t>(row_off) * H,
                static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            for (int b = 0; b < n_blks; ++b) {
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    d_blocks + static_cast<size_t>(b) * cfg.max_batch_rows * H,
                    lm_slab.h_blocks + (static_cast<size_t>(b) * lm_slab.cap_rows + row_off) * H,
                    static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
                if (use_block_prenorm) {
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        d_block_rrs + static_cast<size_t>(b) * cfg.max_batch_rows,
                        lm_slab.h_rrs + static_cast<size_t>(b) * lm_slab.cap_rows + row_off,
                        static_cast<size_t>(rc) * sizeof(float), cudaMemcpyHostToDevice, st));
                }
            }
        };

        // Step 0: Embed all S sub-chunks -> lm_slab.h_buf_a
        for (int c = 0; c < lm_S; ++c) {
            const int row_off = c * lm_sub_R;
            const int rc = std::min(lm_sub_R, lm_G - row_off);
            if (c > 0) INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            for (int r = 0; r < rc; ++r) {
                const int tid = host_tokens[row_off + r];
                if (tid < 0 || tid >= VOCAB) throw std::runtime_error("Token ID out of range");
                std::memcpy(h_emb_pin + static_cast<size_t>(r) * H,
                            h_embed + static_cast<size_t>(tid) * H, H * sizeof(uint16_t));
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_embed_gather, h_emb_pin, static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_p, rc, H, 1e-6f, st);
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                lm_slab.h_buf_a + static_cast<size_t>(row_off) * H, d_p,
                static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
        }
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));

        // Zero-VRAM GPU scratch partition for Half B inside EXISTING d_blocks (144 MiB) + d_shared_arena (400.5 MiB)!
        const size_t sz_lm_out = al256(static_cast<size_t>(lm_G) * H * sizeof(float));
        const size_t sz_lm_pk  = al256(static_cast<size_t>(lm_G) * k_eff_lm * sizeof(int));
        const size_t sz_lm_wt  = al256(static_cast<size_t>(lm_G) * k_eff_lm * sizeof(float));
        const size_t avail_after_out = (shared_arena_bytes > sz_lm_out + sz_lm_pk + sz_lm_wt)
            ? (shared_arena_bytes - sz_lm_out - sz_lm_pk - sz_lm_wt) : 0;
        const size_t per_pair_bytes = (2ull * H + kInter) * sizeof(half);
        const int lm_W_cap_arena = static_cast<int>(avail_after_out / per_pair_bytes);
        const int lm_meta_total = static_cast<int>(expert_store.meta_members_off) + expert_store.max_P_alloc;
        const int lm_slot_items_cap = 448;
        const int lm_W_cap_meta = std::max(256, (lm_meta_total / 2) - 3 * lm_slot_items_cap - 16);
        const int lm_W_cap = std::min(4096, std::min(lm_W_cap_arena, lm_W_cap_meta));
        if (lm_W_cap < 256) {
            throw std::runtime_error("Layer-Major Half B arena too small (lm_W_cap=" + std::to_string(lm_W_cap) + ")");
        }
        const int lm_slot_stride = 3 * lm_slot_items_cap + lm_W_cap;
        uint16_t* const d_lm_mlpn = d_blocks;
        float*    const d_lm_out  = reinterpret_cast<float*>(d_shared_arena);
        size_t lm_off = sz_lm_out;
        half*  const d_lm_x0   = reinterpret_cast<half*>(d_shared_arena + lm_off); lm_off += al256(static_cast<size_t>(lm_W_cap) * H * sizeof(half));
        half*  const d_lm_x1   = reinterpret_cast<half*>(d_shared_arena + lm_off); lm_off += al256(static_cast<size_t>(lm_W_cap) * H * sizeof(half));
        half*  const d_lm_xd   = reinterpret_cast<half*>(d_shared_arena + lm_off); lm_off += al256(static_cast<size_t>(lm_W_cap) * kInter * sizeof(half));
        int*   const d_lm_pick = reinterpret_cast<int*>(d_shared_arena + lm_off);  lm_off += sz_lm_pk;
        float* const d_lm_wts  = reinterpret_cast<float*>(d_shared_arena + lm_off); lm_off += sz_lm_wt;
        if (lm_off > shared_arena_bytes) {
            throw std::runtime_error("Layer-Major Half B arena layout overflow");
        }

        static const bool env_lm_prof = []() {
            const char* e = std::getenv("INKD_LM_PROF");
            return (e && *e && std::atoi(e) != 0);
        }();
        double t_lm_b5 = 0.0, t_lm_ha_h2d = 0.0, t_lm_ha_front = 0.0, t_lm_ha_d2h = 0.0;
        double t_lm_hb_plan = 0.0, t_lm_hb_moe = 0.0, t_lm_hb_epil = 0.0;
        auto lm_now = [&]() {
            if (env_lm_prof) cudaStreamSynchronize(st);
            return std::chrono::steady_clock::now();
        };
        auto lm_add = [&](double& acc, std::chrono::steady_clock::time_point t0) {
            if (env_lm_prof) {
                cudaStreamSynchronize(st);
                acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        };
        // Pre-record down_done_ev and kick off Layer 0 Waves 0..1 prefetch BEFORE Layer 0 Half A!
        INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
        if (cfg.overlap_experts) {
            expert_store.start_prefill_layer_prefetch(0, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, 2, lm_G);
        }

        SuperWavePlan sw_plan;
        for (int l = 0; l < kNumLayers; ++l) {
            // Block 5 (L30..35) with active B5 loop: run sub-chunk by sub-chunk using 100% existing B5 Pass-1/Pass-2 code!
            if (loop_b5.active && l == LoopB5State::kLStart) {
                auto tb5 = lm_now();
                for (int c = 0; c < lm_S; ++c) {
                    const int row_off = c * lm_sub_R;
                    const int rc = prepare_subchunk_meta(c, true);
                    load_blocks_to_gpu(c, dense[LoopB5State::kLStart].blocks_in);
                    if (cfg.overlap_experts && rc >= 256) {
                        expert_store.start_prefill_layer_prefetch(
                            LoopB5State::kLStart, copy_stream, copy_stream2, down_done_ev,
                            wave_ready_ev, wave_aux_ev, (rc >= 512) ? 2 : 1, rc);
                    }
                    for (int ll = LoopB5State::kLStart; ll <= LoopB5State::kLEnd; ++ll) {
                        run_one_layer(ll, /*is_b5_pass2=*/false, /*lm_front_only=*/false);
                    }
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        loop_b5.d_h_p1, d_p,
                        static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
                    ink_b5_halt_and_carry_in<<<rc, 256, 0, st>>>(
                        loop_b5.d_h_p1, loop_b5.d_step_embed, loop_b5.d_carry_norm_w,
                        loop_b5.d_halt_norm_w, loop_b5.d_halt_w1, loop_b5.d_halt_b1,
                        loop_b5.d_halt_w2, loop_b5.d_halt_b2, d_p,
                        loop_b5.d_p_loop, loop_b5.d_p_loop_mapped, H, loop_b5.halt_h, 1e-6f);
                    if (cfg.loop_b5_prefill_t2) {
                        loop_b5_stat_t2 += static_cast<uint64_t>(rc);
                        loop_b5_deferred_prefill_tel = true;
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[0], 0));
                        INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[1], 0));
                        if (env_b5_async_p1 && (rc > LoopB5State::kFastP1Rows) && !loop_b5.use_vram_pack(rc)) {
                            loop_b5.prestage_p2_attn_async(0, rc, copy_stream, /*wait_stage_free=*/false);
                        }
                        if (cfg.overlap_experts && rc >= 256) {
                            expert_store.start_prefill_layer_prefetch(
                                LoopB5State::kLStart, copy_stream, copy_stream2, down_done_ev,
                                wave_ready_ev, wave_aux_ev, (rc >= 512) ? 2 : 1, rc);
                        }
                        for (int ll = LoopB5State::kLStart; ll <= LoopB5State::kLEnd; ++ll) {
                            run_one_layer(ll, /*is_b5_pass2=*/true, /*lm_front_only=*/false);
                        }
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_blocks + static_cast<size_t>(5) * cfg.max_batch_rows * H,
                            loop_b5.d_prelude_blk,
                            static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
                        if (use_block_prenorm) {
                            INKD_CUDA_CHECK(cudaMemcpyAsync(
                                d_block_rrs + static_cast<size_t>(5) * cfg.max_batch_rows,
                                loop_b5.d_prelude_rrs,
                                static_cast<size_t>(rc) * sizeof(float), cudaMemcpyDeviceToDevice, st));
                        }
                        dim3 gbl((H + 255) / 256, rc, 1);
                        ink_b5_blend_out<<<gbl, 256, 0, st>>>(
                            loop_b5.d_h_p1, d_p, loop_b5.d_alpha_out,
                            loop_b5.d_p_loop, loop_b5.d_action,
                            cfg.loop_b5_tau_halt, /*blend_mode=*/1, rc, H);
                    } else {
                        loop_b5.wait_p1_d2h_done(st);
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_p, loop_b5.d_h_p1,
                            static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
                    }
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        lm_slab.h_buf_a + static_cast<size_t>(row_off) * H, d_p,
                        static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        lm_slab.h_blocks + (static_cast<size_t>(5) * lm_slab.cap_rows + row_off) * H,
                        d_blocks + static_cast<size_t>(5) * cfg.max_batch_rows * H,
                        static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
                    if (use_block_prenorm) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            lm_slab.h_rrs + static_cast<size_t>(5) * lm_slab.cap_rows + row_off,
                            d_block_rrs + static_cast<size_t>(5) * cfg.max_batch_rows,
                            static_cast<size_t>(rc) * sizeof(float), cudaMemcpyDeviceToHost, st));
                    }
                }
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                sub_meta_armed = false;
                lm_add(t_lm_b5, tb5);
                if (cfg.overlap_experts && LoopB5State::kLEnd + 1 < kNumLayers) {
                    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
                    expert_store.start_prefill_layer_prefetch(
                        LoopB5State::kLEnd + 1, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, 2, lm_G);
                }
                l = LoopB5State::kLEnd;
                continue;
            }

            const auto& ly = dense[l];
            const bool l47_skip_this = skip_l47_tail_eff && (l == kNumLayers - 1);

            // Half A: Run front (AttnRes + Dense + SWA/Global DSA + ShadowKV + sconv + Router) for all S sub-chunks
            for (int c = 0; c < lm_S; ++c) {
                const int row_off = c * lm_sub_R;
                auto t1 = lm_now();
                const int rc = prepare_subchunk_meta(c, true);
                load_blocks_to_gpu(c, ly.blocks_in);
                lm_add(t_lm_ha_h2d, t1);
                auto t2 = lm_now();
                run_one_layer(l, /*is_b5_pass2=*/false, /*lm_front_only=*/true);
                lm_add(t_lm_ha_front, t2);
                if (l47_skip_this) continue;
                auto t3 = lm_now();
                if (ly.is_boundary) {
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        lm_slab.h_blocks + (static_cast<size_t>(ly.blocks_in) * lm_slab.cap_rows + row_off) * H,
                        d_blocks + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows * H,
                        static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
                    if (use_block_prenorm) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            lm_slab.h_rrs + static_cast<size_t>(ly.blocks_in) * lm_slab.cap_rows + row_off,
                            d_block_rrs + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows,
                            static_cast<size_t>(rc) * sizeof(float), cudaMemcpyDeviceToHost, st));
                    }
                }
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    lm_slab.h_partial + static_cast<size_t>(row_off) * H, d_partial,
                    static_cast<size_t>(rc) * H * sizeof(float), cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    lm_slab.h_buf_a + static_cast<size_t>(row_off) * H, d_mlp_normed,
                    static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    lm_slab.h_pick + static_cast<size_t>(row_off) * k_eff_lm, d_pick,
                    static_cast<size_t>(rc) * k_eff_lm * sizeof(int), cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    lm_slab.h_wts + static_cast<size_t>(row_off) * k_eff_lm, d_wts,
                    static_cast<size_t>(rc) * k_eff_lm * sizeof(float), cudaMemcpyDeviceToHost, st));
                lm_add(t_lm_ha_d2h, t3);
            }
            if (l47_skip_this) continue;
            auto tp0 = std::chrono::steady_clock::now();
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            sub_meta_armed = false;

            // Half B: Whole-super-chunk EXL3 MoE (EACH cold RAM expert streamed across PCIe5 ONCE for all lm_G tokens!)
            auto& le = expert_store.layers[l];
            if (expert_store.pf_layer != l) INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
            expert_store.plan_and_start_super_layer(
                l, lm_slab.h_pick, lm_G * k_eff_lm, lm_W_cap, lm_slot_items_cap,
                copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev,
                sw_plan, k_eff_lm, cfg.enable_dyn_cache, lm_sub_R);
            if (env_lm_prof) t_lm_hb_plan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            auto tmoe = lm_now();
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_lm_mlpn, lm_slab.h_buf_a, static_cast<size_t>(lm_G) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_lm_pick, lm_slab.h_pick, static_cast<size_t>(lm_G) * k_eff_lm * sizeof(int), cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_lm_wts, lm_slab.h_wts, static_cast<size_t>(lm_G) * k_eff_lm * sizeof(float), cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaMemsetAsync(d_lm_out, 0, static_cast<size_t>(lm_G) * H * sizeof(float), st));

            int mslot = 0;
            bool mslot_used[2] = {false, false};
            auto run_super_batch = [&](const SuperBatch& sb, const int64_t* tp_g, const int64_t* tp_u, const int64_t* tp_d) {
                if (sb.n_pairs <= 0) return;
                const int sidx = (mslot++) & 1;
                if (mslot_used[sidx]) {
                    INKD_CUDA_CHECK(cudaEventSynchronize(lm_slab.meta_ev[sidx]));
                }
                int* h_base = expert_store.h_meta_slab + static_cast<size_t>(sidx) * lm_slot_stride;
                int* d_base = expert_store.d_meta_slab + static_cast<size_t>(sidx) * lm_slot_stride;
                const size_t n_it_ints = sb.items.size();
                const size_t n_mb_ints = sb.members.size();
                std::memcpy(h_base, sb.items.data(), n_it_ints * sizeof(int));
                std::memcpy(h_base + n_it_ints, sb.members.data(), n_mb_ints * sizeof(int));
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    d_base, h_base, (n_it_ints + n_mb_ints) * sizeof(int), cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaEventRecord(lm_slab.meta_ev[sidx], st));
                mslot_used[sidx] = true;

                const int* d_it = d_base;
                const int* d_mb = d_base + n_it_ints;
                launch_exl3_rot_in_wave(
                    d_lm_mlpn, H, d_mb, d_lm_pick, le.d_suh_g, le.d_suh_u,
                    d_lm_x0, d_lm_x1, sb.n_pairs, H, k_eff_lm, kNumExperts, st);
                launch_exl3_prompt_gu_v2(
                    le.bits_g, d_lm_x0, d_lm_x1, tp_g, tp_u, d_it, d_mb,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_lm_xd,
                    H, kInter, sb.off16, sb.cnt16, sb.off32, sb.cnt32, sb.off64, sb.cnt64,
                    st, /*contig_x=*/true, le.codebook, le.k2_mask_g, le.d_k2_g);
                launch_exl3_prompt_down_v2(
                    le.bits_d, d_lm_xd, tp_d, d_it, d_mb,
                    le.d_svh_d, d_lm_wts, d_lm_out,
                    kInter, H, k_eff_lm, sb.off16, sb.cnt16, sb.off32, sb.cnt32, sb.off64, sb.cnt64,
                    /*do_accum=*/true, st, nullptr, nullptr, le.codebook, le.k2_mask_d, le.d_k2_d);
            };

            const size_t n_vb = sw_plan.vram_batches.size();
            size_t vb_next = 0;
            if (sw_plan.n_waves > 0) {
                if (vb_next < n_vb) run_super_batch(sw_plan.vram_batches[vb_next++], le.d_tp_vram_g, le.d_tp_vram_u, le.d_tp_vram_d);
                for (int w = 0; w < sw_plan.n_waves; ++w) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[w], 0));
                    for (const auto& sb : sw_plan.ram_wave_batches[static_cast<size_t>(w)]) {
                        run_super_batch(sb, le.d_tp_g, le.d_tp_u, le.d_tp_d);
                    }
                    const int slot = w & 1;
                    INKD_CUDA_CHECK(cudaEventRecord(wave_done_ev[slot], st));
                    if (w + 2 < sw_plan.n_waves) {
                        expert_store.enqueue_next_prefill_wave(
                            l, w + 2, copy_stream, copy_stream2, wave_done_ev[slot], wave_ready_ev, wave_aux_ev);
                    }
                    if (w + 1 < sw_plan.n_waves) {
                        const size_t target_vb = 1 + ((static_cast<size_t>(w + 1) * (n_vb > 1 ? n_vb - 1 : 0)) / static_cast<size_t>(std::max(1, sw_plan.n_waves - 1)));
                        while (vb_next < target_vb && vb_next < n_vb) {
                            run_super_batch(sw_plan.vram_batches[vb_next++], le.d_tp_vram_g, le.d_tp_vram_u, le.d_tp_vram_d);
                        }
                    }
                }
            }
            // All RAM waves done reading stage_buf -> immediately record down_done_ev & prefetch Layer l+1 Waves 0..1!
            // Overlaps Layer l+1 PCIe5 H2D (~800 MiB) behind remaining VRAM batches + Epilogue + Layer l+1 Half A!
            INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
            const bool next_is_lm_layer = (l + 1 < kNumLayers) && !(loop_b5.active && (l + 1 == LoopB5State::kLStart)) &&
                                          !(skip_l47_tail_eff && (l + 1 == kNumLayers - 1));
            const bool next_uses_slab_pf = shadow_kv_active && (((l + 1) % 6) == 5) && !shadow_kv.is_all_resident((l + 1) / 6);
            if (cfg.overlap_experts && next_is_lm_layer && !next_uses_slab_pf) {
                expert_store.start_prefill_layer_prefetch(l + 1, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, 2, lm_G);
            }
            while (vb_next < n_vb) {
                run_super_batch(sw_plan.vram_batches[vb_next++], le.d_tp_vram_g, le.d_tp_vram_u, le.d_tp_vram_d);
            }
            lm_add(t_lm_hb_moe, tmoe);
            auto tepil = lm_now();

            // Half B Epilogue: Shared Expert (reusing free tail of d_shared_arena after d_lm_out!) + sequential mlp_sconv -> lm_slab.h_buf_a
            uint16_t* saved_deq = d_dequant_tmp;
            __nv_fp8_e4m3* saved_xfp8 = d_x_fp8;
            float* saved_xfp8s = d_x_fp8_s;
            uint8_t* saved_xmxfp8s = d_x_mxfp8_s;
            if (shared_experts.active) {
                uint8_t* tail_ptr = d_shared_arena + sz_lm_out;
                d_dequant_tmp = reinterpret_cast<uint16_t*>(tail_ptr);
                d_x_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(tail_ptr);
                const size_t sz_xf = al256(static_cast<size_t>(SharedExpertsState::kSharedTileRows) * H * sizeof(__nv_fp8_e4m3));
                const size_t sz_xs = al256(static_cast<size_t>(SharedExpertsState::kSharedTileRows) * sizeof(float));
                d_x_fp8_s = reinterpret_cast<float*>(tail_ptr + sz_xf);
                d_x_mxfp8_s = tail_ptr + sz_xf + sz_xs;
            }
            for (int c = 0; c < lm_S; ++c) {
                const int row_off = c * lm_sub_R;
                const int rc = std::min(lm_sub_R, lm_G - row_off);
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    d_partial, lm_slab.h_partial + static_cast<size_t>(row_off) * H,
                    static_cast<size_t>(rc) * H * sizeof(float), cudaMemcpyHostToDevice, st));
                float* mlp_out_c = d_lm_out + static_cast<size_t>(row_off) * H;
                if (shared_experts.active) {
                    const int tile = shared_experts.scratch_tile_rows;
                    const uint16_t* mlpn_c = d_lm_mlpn + static_cast<size_t>(row_off) * H;
                    for (int r0 = 0; r0 < rc; r0 += tile) {
                        const int trc = std::min(tile, rc - r0);
                        linear_forward(shared_experts.gu_proj[l], mlpn_c + static_cast<size_t>(r0) * H, trc, shared_experts.d_sh_gu, false, st);
                        const size_t sh_mid_n = static_cast<size_t>(trc) * kInter;
                        ink_swiglu_softcap_bf16<<<static_cast<unsigned int>((sh_mid_n + 255) / 256), 256, 0, st>>>(
                            shared_experts.d_sh_gu, shared_experts.d_sh_mid, trc, kInter, 4.0f, 25.0f);
                        linear_forward(shared_experts.down_proj[l], shared_experts.d_sh_mid, trc, shared_experts.d_sh_out + static_cast<size_t>(r0) * H, false, st);
                    }
                    const size_t n_el = static_cast<size_t>(rc) * H;
                    ink_add_bf16_to_f32<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(
                        shared_experts.d_sh_out, mlp_out_c, n_el);
                }
                dim3 gcm((H + 255) / 256, 1, (rc + 31) / 32);
                ink_conv_static_fast<false, 2><<<gcm, 256, 0, st>>>(
                    mlp_out_c, d_conv_m[l], ly.d_mlp_sconv_w,
                    nullptr, d_partial, d_p, nullptr, 1, H, rc);
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    lm_slab.h_buf_a + static_cast<size_t>(row_off) * H, d_p,
                    static_cast<size_t>(rc) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
            }
            d_dequant_tmp = saved_deq;
            d_x_fp8 = saved_xfp8;
            d_x_fp8_s = saved_xfp8s;
            d_x_mxfp8_s = saved_xmxfp8s;
            lm_add(t_lm_hb_epil, tepil);
        }
        if (env_lm_prof) {
            fprintf(stderr,
                "[inkd-lm-prof G=%d sub=%d] B5=%.1fms | HA_h2d=%.1fms HA_front=%.1fms HA_d2h=%.1fms | HB_plan=%.1fms HB_moe=%.1fms HB_epil=%.1fms | sum=%.1fms\n",
                lm_G, lm_sub_R, t_lm_b5, t_lm_ha_h2d, t_lm_ha_front, t_lm_ha_d2h,
                t_lm_hb_plan, t_lm_hb_moe, t_lm_hb_epil,
                t_lm_b5 + t_lm_ha_h2d + t_lm_ha_front + t_lm_ha_d2h + t_lm_hb_plan + t_lm_hb_moe + t_lm_hb_epil);
        }

        // If final logits needed, load last sub-chunk (c = lm_S - 1) into d_p + d_blocks[0..7] for Step 3!
        if (!skip_logits) {
            const int last_c = lm_S - 1;
            const int last_rc = prepare_subchunk_meta(last_c, false);
            rows = last_rc;
            load_blocks_to_gpu(last_c, 8);
        } else {
            rows = lm_G;
        }
    } else {
    // Kick off Layer 0 PCIe5 RAM expert prefetch BEFORE Layer 0's 2a..2f + rot_in + VRAM MoE!
    if (rows >= 256 && cfg.overlap_experts && !loop_probe.active) {
        const int pf_waves = (rows >= 512) ? 2 : 1;
        expert_store.start_prefill_layer_prefetch(0, copy_stream, copy_stream2, down_done_ev, wave_ready_ev, wave_aux_ev, pf_waves, rows);
    }
    // Staggered background host-slab pre-allocation overlapped 100% with GPU compute:
    //   - ShadowKV slabs (needed at L5) allocated on bg thread during L0..L4 (~48 ms hidden behind ~200+ ms GPU!)
    //   - Loop-B5 p1 host slab (needed at L30) allocated on bg thread during L5..L29 (~75-150 ms hidden behind ~1s GPU!)
    std::thread skv_slab_thr, b5_slab_thr;
    std::exception_ptr skv_slab_err = nullptr, b5_slab_err = nullptr;
    struct SlabThrGuard {
        std::thread& t;
        ~SlabThrGuard() { if (t.joinable()) t.join(); }
    };
    SlabThrGuard skv_guard{skv_slab_thr}, b5_guard{b5_slab_thr};
    const bool want_bg_b5_slab = loop_b5.active && (rows > LoopB5State::kFastP1Rows) &&
        !loop_b5.use_vram_pack(rows) &&
        (!loop_b5.h_p1_prefill_slab || loop_b5.h_p1_slab_rows < rows);
    const int skv_hi_pg = (shadow_kv_active && !multi_slot && rows > 0)
        ? ((seg_pos0[0] + rows - 1) >> kShadowPageShift) : -1;
    bool want_bg_skv_slab = false;
    if (skv_hi_pg >= 0) {
        const int need_slabs = (skv_hi_pg >> kShadowSlabPageShift) + 1;
        for (int g = 0; g < shadow_kv.num_layers; ++g) {
            if (need_slabs > static_cast<int>(shadow_kv.host_slabs_h[g].size())) {
                want_bg_skv_slab = true;
                break;
            }
        }
    }
    int cur_gpu_dev = 0;
    if (want_bg_skv_slab || want_bg_b5_slab) {
        INKD_CUDA_CHECK(cudaGetDevice(&cur_gpu_dev));
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (l == 5 && skv_slab_thr.joinable()) {
            skv_slab_thr.join();
            if (skv_slab_err) std::rethrow_exception(skv_slab_err);
        }
        if (l == LoopB5State::kLStart && b5_slab_thr.joinable()) {
            b5_slab_thr.join();
            if (b5_slab_err) std::rethrow_exception(b5_slab_err);
        }
        run_one_layer(l, /*is_b5_pass2=*/false);
        if (l == 0) {
            if (want_bg_skv_slab) {
                skv_slab_thr = std::thread([this, cur_gpu_dev, skv_hi_pg, &skv_slab_err]() {
                    try {
                        INKD_CUDA_CHECK(cudaSetDevice(cur_gpu_dev));
                        shadow_kv.ensure_host_slabs_all(skv_hi_pg);
                    } catch (...) {
                        skv_slab_err = std::current_exception();
                    }
                });
            } else if (want_bg_b5_slab) {
                const int req_rows = rows;
                b5_slab_thr = std::thread([this, cur_gpu_dev, req_rows, &b5_slab_err]() {
                    try {
                        INKD_CUDA_CHECK(cudaSetDevice(cur_gpu_dev));
                        loop_b5.ensure_p1_host_slab(req_rows);
                    } catch (...) {
                        b5_slab_err = std::current_exception();
                    }
                });
            }
        } else if (l == 5 && want_bg_skv_slab && want_bg_b5_slab) {
            const int req_rows = rows;
            b5_slab_thr = std::thread([this, cur_gpu_dev, req_rows, &b5_slab_err]() {
                try {
                    INKD_CUDA_CHECK(cudaSetDevice(cur_gpu_dev));
                    loop_b5.ensure_p1_host_slab(req_rows);
                } catch (...) {
                    b5_slab_err = std::current_exception();
                }
            });
        }
        if (loop_b5.active && l == LoopB5State::kLEnd) {
            // Native StepFun B5 (L30..35) Pass-1 KV Read-Only Loop
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                loop_b5.d_h_p1, d_p,
                static_cast<size_t>(rows) * H * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, st));
            if (rows <= 16 && loop_b5.rows_cap >= 64 + 16 * 16 && d_qkpv_counts != nullptr) {
                ink_launch_pdl(ink_env_pdl_enabled(), dim3(rows, 16), dim3(256), 0, st,
                    ink_b5_halt_and_carry_in_split<16>,
                    (const uint16_t*)loop_b5.d_h_p1,
                    (const uint16_t*)loop_b5.d_step_embed,
                    (const uint16_t*)loop_b5.d_carry_norm_w,
                    (const uint16_t*)loop_b5.d_halt_norm_w,
                    (const uint16_t*)loop_b5.d_halt_w1,
                    (const uint16_t*)loop_b5.d_halt_b1,
                    (const uint16_t*)loop_b5.d_halt_w2,
                    (const uint16_t*)loop_b5.d_halt_b2,
                    d_p,
                    loop_b5.d_p_loop,
                    loop_b5.d_p_loop_mapped,
                    d_qkpv_counts,
                    H,
                    loop_b5.halt_h,
                    1e-6f);
            } else {
                ink_b5_halt_and_carry_in<<<rows, 256, 0, st>>>(
                    loop_b5.d_h_p1,
                    loop_b5.d_step_embed,
                    loop_b5.d_carry_norm_w,
                    loop_b5.d_halt_norm_w,
                    loop_b5.d_halt_w1,
                    loop_b5.d_halt_b1,
                    loop_b5.d_halt_w2,
                    loop_b5.d_halt_b2,
                    d_p,
                    loop_b5.d_p_loop,
                    loop_b5.d_p_loop_mapped,
                    H,
                    loop_b5.halt_h,
                    1e-6f);
            }

            const bool is_prefill_chunk = (rows > MTP_BLOCK);
            bool has_decode_segs = false;
            if (seg_is_decode != nullptr) {
                for (int s = 0; s < n_batch_segs; ++s) {
                    if (seg_is_decode[s]) { has_decode_segs = true; break; }
                }
            }
            bool need_p2 = false;
            int active_count = 0;
            int blend_mode = 0;
            if (is_prefill_chunk && cfg.loop_b5_prefill_t2 && !has_decode_segs) {
                need_p2 = true;
                active_count = rows;
                blend_mode = 1;
                loop_b5_stat_t2 += static_cast<uint64_t>(rows);
                loop_b5_deferred_prefill_tel = true;
            } else {
                // Zero-sleep mapped spin-wait replacing cudaStreamSynchronize(st)!
                INKD_CUDA_CHECK(cudaEventRecord(loop_b5.halt_done_ev, st));
                expert_store.spin_wait_event(loop_b5.halt_done_ev, cfg.moe_spin_us);
                {
                    const bool has_per_seg_seeds = (gpu_sample && sample_params != nullptr && !(n_sample_rows > 0 && sample_row_indices != nullptr));
                    int r_cursor = 0;
                    bool any_stoch = false;
                    bool any_force_t2 = false;
                    for (int s = 0; s < n_batch_segs; ++s) {
                        const int sl = seg_slots[s];
                        const int nr = (n_batch_segs == 1) ? rows : seg_nrows[s];
                        const bool seg_stoch = slot_is_stochastic(sl);
                        const bool seg_force_t2 = (seg_is_decode != nullptr) && (!seg_is_decode[s]) &&
                                                  cfg.loop_b5_prefill_t2 && (nr > MTP_BLOCK);
                        if (seg_stoch) any_stoch = true;
                        if (seg_force_t2) any_force_t2 = true;
                        const uint64_t base_seed = seg_seeds
                            ? seg_seeds[s]
                            : (has_per_seg_seeds ? sample_params[s].seed : 42ull);
                        for (int lr = 0; lr < nr; ++lr) {
                            const int r = r_cursor + lr;
                            const float p = loop_b5.h_p_loop_pin[r];
                            uint8_t act = 0u;
                            if (seg_force_t2) {
                                act = 2u;
                            } else if (seg_stoch) {
                                const int pos = seg_pos0[s] + lr;
                                uint64_t z = base_seed
                                    ^ (static_cast<uint64_t>(sl) * 0x9E3779B97F4A7C15ull)
                                    ^ (static_cast<uint64_t>(pos) * 0xBF58476D1CE4E5B9ull)
                                    ^ 0xB5B5B5B5B5B5B5B5ull;
                                z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull;
                                z ^= z >> 27; z *= 0x94D049BB133111EBull;
                                z ^= z >> 31;
                                const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
                                act = (u < static_cast<double>(p)) ? 2u : 0u;
                            } else {
                                act = (p >= cfg.loop_b5_tau_halt) ? 1u : 0u;
                            }
                            loop_b5.h_action_pin[r] = act;
                            if (act != 0u) {
                                need_p2 = true;
                                if (active_count < LoopB5State::kMaxCompactRows) {
                                    loop_b5.h_sparse_rows_pin[active_count] = make_int4(r, r_cursor, sl, 0);
                                }
                                active_count++;
                                loop_b5_stat_t2++;
                            } else {
                                loop_b5_stat_t1++;
                            }
                        }
                        const int last_r = r_cursor + nr - 1;
                        slot_last_p_loop[sl] = loop_b5.h_p_loop_pin[last_r];
                        slot_last_loop_action[sl] = (loop_b5.h_action_pin[last_r] != 0u) ? 1u : 0u;
                        r_cursor += nr;
                    }
                    if (need_p2 && (any_stoch || any_force_t2)) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            loop_b5.d_action, loop_b5.h_action_pin,
                            static_cast<size_t>(rows) * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, st));
                        blend_mode = 3;
                    } else {
                        blend_mode = 0;
                    }
                }
            }

            if (need_p2) {
                // Drain async d2h_stream SLRU promotions from Pass-1 L30..35 before Pass-2 re-enters L30..35!
                // Prevents pick_stream/compute_stream from observing stale d_in_vram/d_tp_vram_* or overwritten vram_dst.
                INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, promo_done_ev[0], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, promo_done_ev[1], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[0], 0));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, promo_done_ev[1], 0));
                if (rows > MTP_BLOCK) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev[0], 0));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, promo_done_ev[1], 0));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, promo_done_ev[0], 0));
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_stream2, promo_done_ev[1], 0));
                }
                const bool do_sparse_p2 = cfg.loop_b5_sparse_p2 && !is_prefill_chunk &&
                                          (rows > 1) && (rows <= MTP_BLOCK) &&
                                          (active_count > 0) && (active_count < rows) &&
                                          (active_count <= kMaxSlotsCap);
                if (rows <= MTP_BLOCK) {
                    l2_prefetch_front_begin(LoopB5State::kLStart, st);
                }
                if (do_sparse_p2) {
                    loop_b5_stat_p2_rows_saved += static_cast<uint64_t>(rows - active_count);
                    const int orig_rows = rows;
                    const int orig_n_batch_segs = n_batch_segs;
                    const int orig_n_swa_segs = n_swa_segs;
                    const int orig_n_tiles = n_tiles;
                    const int orig_max_seg_rows = max_seg_rows;
                    const int orig_max_pos_hi = max_pos_hi;
                    const int orig_max_swa_grid_z = max_swa_grid_z;

                    // Disjoint pinned host staging inside LoopB5State::h_sp_meta_pin (zero race with h_*_pin!)
                    uint8_t* sp_cur = loop_b5.h_sp_meta_pin;
                    auto sp_alloc = [&](size_t bytes) -> uint8_t* {
                        uint8_t* p = sp_cur;
                        sp_cur += (bytes + 63ull) & ~63ull;
                        return p;
                    };
                    int* sp_rpos = reinterpret_cast<int*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(int)));
                    int* sp_rseg = reinterpret_cast<int*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(int)));
                    int* sp_rslot = reinterpret_cast<int*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(int)));
                    InkSeg* sp_segs = reinterpret_cast<InkSeg*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(InkSeg)));
                    InkSeg* sp_gsegs = reinterpret_cast<InkSeg*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(InkSeg)));
                    int4* sp_csegs = reinterpret_cast<int4*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(int4)));
                    int2* sp_tiles = reinterpret_cast<int2*>(sp_alloc(static_cast<size_t>(active_count) * sizeof(int2)));

                    int sp_max_pos_hi = 0;
                    int sp_max_swa_grid_z = 1;
                    for (int j = 0; j < active_count; ++j) {
                        const int orig_r = loop_b5.h_sparse_rows_pin[j].x;
                        const int sl = h_rslot_pin[orig_r];
                        const int p = h_rpos_pin[orig_r];
                        sp_rpos[j] = p;
                        sp_rseg[j] = j;
                        sp_rslot[j] = sl;
                        sp_segs[j] = InkSeg{j, 1, p, 0, elastic_bank1_active ? 0ll : (static_cast<long long>(sl) * static_cast<long long>(swa_slot_elems))};
                        sp_gsegs[j] = InkSeg{j, 1, p, 0, elastic_bank1_active ? 0ll : (static_cast<long long>(sl) * static_cast<long long>(glob_slot_elems))};
                        sp_csegs[j] = make_int4(j, 1, sl, p);
                        sp_tiles[j] = make_int2(j, 0);
                        sp_max_pos_hi = std::max(sp_max_pos_hi, p);
                        const int tile_lo = std::max(0, p - SWA_WIN + 1);
                        sp_max_swa_grid_z = std::max(sp_max_swa_grid_z, (p / 256) - (tile_lo / 256) + 1);
                    }

                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        loop_b5.d_sparse_rows, loop_b5.h_sparse_rows_pin,
                        static_cast<size_t>(active_count) * sizeof(int4), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rpos, sp_rpos, static_cast<size_t>(active_count) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rseg, sp_rseg, static_cast<size_t>(active_count) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rslot, sp_rslot, static_cast<size_t>(active_count) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, sp_segs, static_cast<size_t>(active_count) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_global_segs, sp_gsegs, static_cast<size_t>(active_count) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_segs, sp_csegs, static_cast<size_t>(active_count) * sizeof(int4), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_tiles, sp_tiles, static_cast<size_t>(active_count) * sizeof(int2), cudaMemcpyHostToDevice, st));

                    dim3 gsave((H + 255) / 256, orig_rows, 6);
                    ink_b5_save_blocks<<<gsave, 256, 0, st>>>(
                        d_blocks, use_block_prenorm ? d_block_rrs : nullptr, d_p,
                        loop_b5.d_saved_blocks, loop_b5.d_saved_rrs, loop_b5.d_p2_tmp,
                        orig_rows, cfg.max_batch_rows, LoopB5State::kMaxCompactRows, H);
                    dim3 gcomp((H + 255) / 256, active_count, 6);
                    ink_b5_gather_compact<<<gcomp, 256, 0, st>>>(
                        loop_b5.d_saved_blocks, loop_b5.d_saved_rrs, loop_b5.d_p2_tmp,
                        d_blocks, use_block_prenorm ? d_block_rrs : nullptr, d_p,
                        loop_b5.d_sparse_rows, active_count, cfg.max_batch_rows, LoopB5State::kMaxCompactRows, H);

                    rows = active_count;
                    n_batch_segs = active_count;
                    n_swa_segs = active_count;
                    n_tiles = active_count;
                    max_seg_rows = 1;
                    max_pos_hi = sp_max_pos_hi;
                    max_swa_grid_z = sp_max_swa_grid_z;
                    b5_p2_sparse = true;

                    for (int ll = LoopB5State::kLStart; ll <= LoopB5State::kLEnd; ++ll) {
                        run_one_layer(ll, /*is_b5_pass2=*/true);
                    }

                    // Restore original d_blocks[0..5], d_block_rrs[0..5], metadata, and scatter-blend active rows!
                    dim3 grest((H + 255) / 256, orig_rows, 6);
                    ink_b5_restore_blocks_and_copy_p2<<<grest, 256, 0, st>>>(
                        loop_b5.d_saved_blocks, loop_b5.d_saved_rrs, d_p,
                        d_blocks, use_block_prenorm ? d_block_rrs : nullptr, loop_b5.d_p2_tmp,
                        orig_rows, active_count, cfg.max_batch_rows, LoopB5State::kMaxCompactRows, H);
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        d_blocks + static_cast<size_t>(5) * cfg.max_batch_rows * H,
                        loop_b5.d_prelude_blk,
                        static_cast<size_t>(orig_rows) * H * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st));
                    if (use_block_prenorm) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_block_rrs + static_cast<size_t>(5) * cfg.max_batch_rows,
                            loop_b5.d_prelude_rrs,
                            static_cast<size_t>(orig_rows) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st));
                    }
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rpos, h_rpos_pin, static_cast<size_t>(orig_rows) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rseg, h_rseg_pin, static_cast<size_t>(orig_rows) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rslot, h_rslot_pin, static_cast<size_t>(orig_rows) * sizeof(int), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, h_seg_pin, static_cast<size_t>(orig_n_swa_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_global_segs, h_global_segs_pin, static_cast<size_t>(orig_n_batch_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_segs, h_conv_segs_pin, static_cast<size_t>(orig_n_batch_segs) * sizeof(int4), cudaMemcpyHostToDevice, st));
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_tiles, h_tiles_pin, static_cast<size_t>(orig_n_tiles) * sizeof(int2), cudaMemcpyHostToDevice, st));

                    rows = orig_rows;
                    n_batch_segs = orig_n_batch_segs;
                    n_swa_segs = orig_n_swa_segs;
                    n_tiles = orig_n_tiles;
                    max_seg_rows = orig_max_seg_rows;
                    max_pos_hi = orig_max_pos_hi;
                    max_swa_grid_z = orig_max_swa_grid_z;
                    b5_p2_sparse = false;

                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        d_p, loop_b5.d_h_p1,
                        static_cast<size_t>(orig_rows) * H * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st));
                    dim3 gsb((H + 255) / 256, active_count, 1);
                    ink_b5_scatter_blend_out<<<gsb, 256, 0, st>>>(
                        loop_b5.d_h_p1, loop_b5.d_p2_tmp, d_p, loop_b5.d_alpha_out,
                        loop_b5.d_p_loop, loop_b5.d_action, loop_b5.d_sparse_rows,
                        cfg.loop_b5_tau_halt, blend_mode, active_count, H);
                } else {
                    if (env_b5_async_p1 && (rows > LoopB5State::kFastP1Rows) && !loop_b5.use_vram_pack(rows)) {
                        // Pre-stage Pass-2 L30 p1_attn FIRST on copy_stream before L30 expert prefetch!
                        loop_b5.prestage_p2_attn_async(0, rows, copy_stream, /*wait_stage_free=*/false);
                    }
                    if (is_prefill_chunk && rows >= 256 && cfg.overlap_experts && !loop_probe.active) {
                        const int pf_waves = (rows >= 512) ? 2 : 1;
                        expert_store.start_prefill_layer_prefetch(
                            LoopB5State::kLStart, copy_stream, copy_stream2, down_done_ev,
                            wave_ready_ev, wave_aux_ev, pf_waves, rows);
                    }
                    for (int ll = LoopB5State::kLStart; ll <= LoopB5State::kLEnd; ++ll) {
                        run_one_layer(ll, /*is_b5_pass2=*/true);
                    }
                    // Restore clean prelude d_blocks[5] + d_block_rrs[5] for downstream L36..47 & output_query!
                    INKD_CUDA_CHECK(cudaMemcpyAsync(
                        d_blocks + static_cast<size_t>(5) * cfg.max_batch_rows * H,
                        loop_b5.d_prelude_blk,
                        static_cast<size_t>(rows) * H * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, st));
                    if (use_block_prenorm) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_block_rrs + static_cast<size_t>(5) * cfg.max_batch_rows,
                            loop_b5.d_prelude_rrs,
                            static_cast<size_t>(rows) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st));
                    }
                    dim3 gbl((H + 255) / 256, rows, 1);
                    ink_b5_blend_out<<<gbl, 256, 0, st>>>(
                        loop_b5.d_h_p1, d_p, loop_b5.d_alpha_out,
                        loop_b5.d_p_loop, loop_b5.d_action,
                        cfg.loop_b5_tau_halt, blend_mode, rows, H);
                }
            } else {
                // Fast early exit: 0 Pass-2 layers executed; drain async Pass-1 D2H if active, prefetch L36 & restore Pass-1 h_1!
                loop_b5.wait_p1_d2h_done(st);
                if (rows <= MTP_BLOCK) {
                    l2_prefetch_front_begin(LoopB5State::kLEnd + 1, st);
                }
                INKD_CUDA_CHECK(cudaMemcpyAsync(
                    d_p, loop_b5.d_h_p1,
                    static_cast<size_t>(rows) * H * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, st));
            }
        }
        if (loop_probe.active && l == loop_probe.l_end && loop_probe.l_start >= 0 && loop_probe.gamma > 0.0f) {
            const int B_start = loop_probe.l_start / 6;
            const int B_end = loop_probe.l_end / 6;
            const size_t n_elem = static_cast<size_t>(rows) * H;
            std::vector<uint16_t> h_p1(n_elem), h_bprev(n_elem), h_bmid1(B_end > B_start ? n_elem : 0);
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            INKD_CUDA_CHECK(cudaMemcpy(h_p1.data(), d_p, n_elem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            // d_blocks[B_start] holds the prelude block right before L_start!
            uint16_t* d_bstart = d_blocks + static_cast<size_t>(B_start) * cfg.max_batch_rows * H;
            uint16_t* d_bend   = d_blocks + static_cast<size_t>(B_end) * cfg.max_batch_rows * H;
            INKD_CUDA_CHECK(cudaMemcpy(h_bprev.data(), d_bstart, n_elem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (B_end > B_start) {
                INKD_CUDA_CHECK(cudaMemcpy(h_bmid1.data(), d_bend, n_elem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            auto bf2f = [](uint16_t u) -> float {
                uint32_t x = static_cast<uint32_t>(u) << 16;
                float f; std::memcpy(&f, &x, 4); return f;
            };
            auto f2bf = [](float f) -> uint16_t {
                uint32_t x; std::memcpy(&x, &f, 4);
                return static_cast<uint16_t>((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
            };
            // Reset conv states for looped layers so Pass 2 starts cleanly at pos=0
            for (int ll = loop_probe.l_start; ll <= loop_probe.l_end; ++ll) {
                INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_k[ll], 0, 3ull * KV_DIM * sizeof(float), st));
                INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_v[ll], 0, 3ull * KV_DIM * sizeof(float), st));
                INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_a[ll], 0, 3ull * H * sizeof(float), st));
                INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_m[ll], 0, 3ull * H * sizeof(float), st));
            }
            // Prepare Pass-2 entry d_p
            const float g = loop_probe.gamma;
            std::vector<uint16_t> h_entry(n_elem);
            if (loop_probe.mode == 0) {
                // Mode 0 (Carry-In): d_p_entry = (1 - g) * b_prev + g * h_p1
                for (size_t i = 0; i < n_elem; ++i) {
                    h_entry[i] = f2bf((1.0f - g) * bf2f(h_bprev[i]) + g * bf2f(h_p1[i]));
                }
            } else {
                // Mode 1 (Ouro Blend-Out): Pass 2 runs from full h_p1, then outputs are blended
                h_entry = h_p1;
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_p, h_entry.data(), n_elem * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            for (int ll = loop_probe.l_start; ll <= loop_probe.l_end; ++ll) {
                run_one_layer(ll);
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<uint16_t> h_p2(n_elem);
            INKD_CUDA_CHECK(cudaMemcpy(h_p2.data(), d_p, n_elem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            // Measure Pass-1 vs Pass-2 state similarity (fixed-point geometry!)
            double dot = 0.0, n1 = 0.0, n2 = 0.0, d2 = 0.0;
            for (size_t i = 0; i < n_elem; ++i) {
                double a = bf2f(h_p1[i]), b = bf2f(h_p2[i]);
                dot += a * b; n1 += a * a; n2 += b * b; d2 += (b - a) * (b - a);
            }
            loop_probe.last_p1_p2_cos = dot / (std::sqrt(n1 * n2) + 1e-12);
            loop_probe.last_p1_p2_rel_delta = std::sqrt(d2 / (n1 + 1e-12));
            // Always restore prelude d_blocks[B_start] so downstream AttnRes keeps clean prelude memory!
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_bstart, h_bprev.data(), n_elem * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            if (loop_probe.mode == 1) {
                std::vector<uint16_t> h_out(n_elem);
                for (size_t i = 0; i < n_elem; ++i) {
                    h_out[i] = f2bf((1.0f - g) * bf2f(h_p1[i]) + g * bf2f(h_p2[i]));
                }
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_p, h_out.data(), n_elem * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
                if (B_end > B_start) {
                    std::vector<uint16_t> h_bmid2(n_elem), h_bmido(n_elem);
                    INKD_CUDA_CHECK(cudaMemcpy(h_bmid2.data(), d_bend, n_elem * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < n_elem; ++i) {
                        h_bmido[i] = f2bf((1.0f - g) * bf2f(h_bmid1[i]) + g * bf2f(h_bmid2[i]));
                    }
                    INKD_CUDA_CHECK(cudaMemcpyAsync(d_bend, h_bmido.data(), n_elem * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
                }
            }
        }
    }

    } // end if (do_layer_major) else

    h1_state.active = false;
    if (do_h1 && h1_state.cuts > 0) {
        spec_stats.h1_cuts += h1_state.cuts;
        spec_stats.h1_rows_saved += h1_state.rows_saved;
    }

    // 3. Final Output AttnRes + RMSNorm + Unembed + Top-1 (CUDA-Graphed on decode; supports sparse per-segment sampling!)
    auto tu = tic();
    const bool use_custom_sample_rows = (n_sample_rows > 0 && sample_row_indices != nullptr);
    if (skip_logits) {
        out_greedy.clear();
        if (out_logprobs) out_logprobs->clear();
        if (cfg.profile || do_layer_major) {
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        } else {
            // Host staging buffers are guarded by embed_h2d_ev at start of next chunk; overlap next chunk's CPU gather with L46-47 GPU tail!
            loop_b5_deferred_prefill_tel = false;
        }
    } else if (use_custom_sample_rows) {
        if (!gpu_sample || !sample_params || n_sample_rows > kMaxSlotsCap) {
            throw std::runtime_error("Custom sample_row_indices requires gpu_sample, sample_params, and n_sample_rows <= kMaxSlotsCap");
        }
        std::memcpy(h_sample_params_pin, sample_params, static_cast<size_t>(n_sample_rows) * sizeof(SlotSampleParams));
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            d_sample_params, h_sample_params_pin,
            static_cast<size_t>(n_sample_rows) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
        for (int j = 0; j < n_sample_rows; ++j) {
            const int r = sample_row_indices[j];
            InkMixArgs fma{};
            for (int b = 0; b < 8; ++b) {
                fma.blocks[b] = d_blocks + (static_cast<size_t>(b) * cfg.max_batch_rows + r) * H;
            }
            fma.partial = d_p + static_cast<size_t>(r) * H;
            fma.partial_bf16 = 1;
            fma.query = d_output_query;
            fma.n_blocks = 8;
            fma.nq = 1;
            fma.norm[0] = d_final_norm;
            fma.out = d_mlp_normed + static_cast<size_t>(j) * H;
            fma.rows = 1;
            fma.C = H;
            fma.eps = 1e-6f;
            run_mix_fast(fma, false, r);
        }
        LinearWeight unembed_view = unembed;
        unembed_view.N = UNPADDED_VOCAB;
        linear_forward(unembed_view, d_mlp_normed, n_sample_rows, d_logits, true /*f32*/, st);
        launch_ink2_softcap(d_logits, static_cast<long long>(n_sample_rows) * UNPADDED_VOCAB, 30.0f, st);
        launch_ink_sample_batched_fast(
            d_logits, UNPADDED_VOCAB, n_sample_rows, d_sample_params, d_sample_scratch,
            d_top1_id, d_sample_logprob, st);
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_greedy_pin, d_top1_id, static_cast<size_t>(n_sample_rows) * sizeof(int), cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_sample_logprob_pin, d_sample_logprob, static_cast<size_t>(n_sample_rows) * sizeof(float), cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        out_greedy.resize(n_sample_rows);
        std::memcpy(out_greedy.data(), h_greedy_pin, static_cast<size_t>(n_sample_rows) * sizeof(int));
        if (out_logprobs) {
            out_logprobs->resize(n_sample_rows);
            std::memcpy(out_logprobs->data(), h_sample_logprob_pin, static_cast<size_t>(n_sample_rows) * sizeof(float));
        }
    } else if (out_batch_verify != nullptr) {
        // B3: Tiled <=8-row exact lossless multi-slot speculative verification (ZERO extra d_logits VRAM!)
        if (!sample_params || !mtp_verify_drafts || !d_batch_verify_out || !h_batch_verify_out_pin) {
            throw std::runtime_error("out_batch_verify requires sample_params, drafts, and batch_verify buffers");
        }
        LinearWeight unembed_view = unembed;
        unembed_view.N = UNPADDED_VOCAB;
        out_greedy.resize(rows);
        for (int r0 = 0; r0 < rows; r0 += MTP_BLOCK) {
            const int rc = std::min(MTP_BLOCK, rows - r0);
            std::memcpy(h_sample_params_pin, sample_params + r0, static_cast<size_t>(rc) * sizeof(SlotSampleParams));
            std::memcpy(h_mtp_verify_drafts_pin, mtp_verify_drafts + r0, static_cast<size_t>(rc) * sizeof(int));
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_params, h_sample_params_pin,
                static_cast<size_t>(rc) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_verify_drafts, h_mtp_verify_drafts_pin,
                static_cast<size_t>(rc) * sizeof(int), cudaMemcpyHostToDevice, st));
            InkMixArgs fma{};
            for (int b = 0; b < 8; ++b) {
                fma.blocks[b] = d_blocks + (static_cast<size_t>(b) * cfg.max_batch_rows + r0) * H;
            }
            fma.partial = d_p + static_cast<size_t>(r0) * H;
            fma.partial_bf16 = 1;
            fma.query = d_output_query;
            fma.n_blocks = 8;
            fma.nq = 1;
            fma.norm[0] = d_final_norm;
            fma.out = d_mlp_normed;
            fma.rows = rc;
            fma.C = H;
            fma.eps = 1e-6f;
            run_mix_fast(fma, false, r0);
            linear_forward(unembed_view, d_mlp_normed, rc, d_logits, true /*f32*/, st);
            launch_ink2_softcap(d_logits, static_cast<long long>(rc) * UNPADDED_VOCAB, 30.0f, st);
            launch_ink_batch_verify_onehot_fast(
                d_logits, UNPADDED_VOCAB, rc,
                d_sample_params, d_mtp_verify_drafts, d_sample_scratch,
                d_top1_id, d_sample_logprob, d_batch_verify_out, st);
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_verify_out_pin, d_batch_verify_out,
                static_cast<size_t>(rc) * sizeof(BatchVerifyRowOut), cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            std::memcpy(out_batch_verify + r0, h_batch_verify_out_pin, static_cast<size_t>(rc) * sizeof(BatchVerifyRowOut));
            for (int j = 0; j < rc; ++j) out_greedy[r0 + j] = h_batch_verify_out_pin[j].argmax_id;
        }
    } else {
    const int tap_work_rows = capture_taps
        ? ((rows <= mtp_tap_cap) ? rows : std::min(rows, mtp_tap_cap + mtp_g2_cap))
        : 0;
    const int work_rows = all_logits ? rows : (capture_taps ? tap_work_rows : 1);
    const int first_row = rows - work_rows;
    const int logit_rows = all_logits ? rows : 1;
    const int logit_off = (!all_logits && capture_taps) ? (work_rows - 1) : 0;
    const bool mtp_verify_mode = (mtp_verify_drafts != nullptr && out_mtp_verify != nullptr);
    const bool use_q_verify = mtp_verify_mode && mtp_verify_use_q && (d_mtp_draft_q != nullptr) && (logit_rows > 1);

    auto run_final = [&]() {
        if (gpu_sample || mtp_verify_mode) {
            // Captured inside final_graph_cache so dynamic temp/top_p/seed/pos/drafts update with ZERO extra host API calls!
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_params, h_sample_params_pin,
                static_cast<size_t>(logit_rows) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
        }
        if (mtp_verify_mode) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_verify_drafts, h_mtp_verify_drafts_pin,
                static_cast<size_t>(logit_rows) * sizeof(int), cudaMemcpyHostToDevice, st));
        }
        InkMixArgs fma{};
        for (int b = 0; b < 8; ++b) {
            fma.blocks[b] = d_blocks + (static_cast<size_t>(b) * cfg.max_batch_rows + first_row) * H;
        }
        fma.partial = d_p + static_cast<size_t>(first_row) * H;
        fma.partial_bf16 = 1;
        fma.query = d_output_query;
        fma.n_blocks = 8;
        fma.nq = 1;
        fma.norm[0] = d_final_norm;
        fma.out = d_mlp_normed;
        fma.rows = work_rows;
        fma.C = H;
        fma.eps = 1e-6f;
        run_mix_fast(fma, work_rows > 8, first_row);

        if (capture_taps) {
            emit_tap_capture(7, d_mlp_normed, first_row);
        }

        LinearWeight unembed_view = unembed;
        unembed_view.N = UNPADDED_VOCAB;
        linear_forward(unembed_view, d_mlp_normed + static_cast<size_t>(logit_off) * H, logit_rows, d_logits, true /*f32*/, st);
        if (mtp_verify_mode) {
            launch_ink2_softcap(d_logits, static_cast<long long>(logit_rows) * UNPADDED_VOCAB, 30.0f, st);
            if (use_q_verify) {
                launch_ink_mtp_verify_sampled_fast(
                    d_logits, UNPADDED_VOCAB, logit_rows,
                    d_sample_params, d_mtp_verify_drafts,
                    d_mtp_draft_q, d_mtp_draft_q_tok, mtp.d_full_to_hot,
                    logit_rows - 1, mtp_draft_q_v,
                    d_sample_scratch, d_top1_id, d_sample_logprob, d_mtp_verify_out, st);
            } else {
                launch_ink_mtp_verify_onehot_fast(
                    d_logits, UNPADDED_VOCAB, logit_rows,
                    d_sample_params, d_mtp_verify_drafts, d_sample_scratch,
                    d_top1_id, d_sample_logprob, d_mtp_verify_out, st);
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                h_mtp_verify_out_pin, d_mtp_verify_out,
                static_cast<size_t>(logit_rows) * sizeof(MtpVerifyRowOut), cudaMemcpyDeviceToHost, st));
        } else if (gpu_sample) {
            // Softcap is REQUIRED before softmax/sampling & RLVR log_softmax!
            launch_ink2_softcap(d_logits, static_cast<long long>(logit_rows) * UNPADDED_VOCAB, 30.0f, st);
            launch_ink_sample_batched_fast(
                d_logits, UNPADDED_VOCAB, logit_rows, d_sample_params, d_sample_scratch,
                d_top1_id, d_sample_logprob, st);
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_greedy_pin, d_top1_id, logit_rows * sizeof(int), cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_sample_logprob_pin, d_sample_logprob, logit_rows * sizeof(float), cudaMemcpyDeviceToHost, st));
        } else {
            if (out_logits_last || out_logits_all) {
                launch_ink2_softcap(d_logits, static_cast<long long>(logit_rows) * UNPADDED_VOCAB, 30.0f, st);
                launch_ink2_top1(d_logits, UNPADDED_VOCAB, logit_rows, UNPADDED_VOCAB, 0, d_top1_val, d_top1_id, st);
            } else if (logit_rows <= MTP_BLOCK) {
                // Strictly monotonic softcap skipped for greedy argmax + 64-block/row multi-SM argmax!
                dim3 gt1(64, logit_rows, 1);
                ink_top1_fast_p1<<<gt1, 256, 0, st>>>(d_logits, UNPADDED_VOCAB, UNPADDED_VOCAB, d_vocab_blk_val, d_vocab_blk_id);
                ink_top1_fast_p2<<<logit_rows, 64, 0, st>>>(d_vocab_blk_val, d_vocab_blk_id, 64, d_top1_val, d_top1_id);
            } else {
                launch_ink2_top1(d_logits, UNPADDED_VOCAB, logit_rows, UNPADDED_VOCAB, 0, d_top1_val, d_top1_id, st);
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_greedy_pin, d_top1_id, logit_rows * sizeof(int), cudaMemcpyDeviceToHost, st));
        }
    };

    if (gpu_sample || mtp_verify_mode) {
        if (!sample_params || logit_rows > kMaxSlotsCap) {
            throw std::runtime_error("gpu_sample/mtp_verify requires valid sample_params and logit_rows <= kMaxSlotsCap");
        }
        std::memcpy(h_sample_params_pin, sample_params, static_cast<size_t>(logit_rows) * sizeof(SlotSampleParams));
    }
    if (mtp_verify_mode) {
        if (logit_rows > MTP_BLOCK) {
            throw std::runtime_error("mtp_verify requires logit_rows <= MTP_BLOCK");
        }
        std::memcpy(h_mtp_verify_drafts_pin, mtp_verify_drafts, static_cast<size_t>(logit_rows) * sizeof(int));
    }

    const bool use_final_graph = cfg.enable_graphs && !cfg.profile && !out_logits_last && !out_logits_all && !loop_probe.active && (rows <= MTP_BLOCK);
    if (do_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_step_u0, st));
    if (use_final_graph) {
        uint64_t fkey = (static_cast<uint64_t>(rows) << 5) |
                        (use_q_verify ? 16u : 0u) |
                        (mtp_verify_mode ? 8u : 0u) |
                        (gpu_sample ? 4u : 0u) |
                        (all_logits ? 2u : 0u) |
                        (capture_taps ? 1u : 0u);
        auto fit = final_graph_cache.find(fkey);
        if (fit == final_graph_cache.end()) {
            cudaGraph_t gr = nullptr;
            INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            run_final();
            INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            cudaGraphExec_t exec = nullptr;
            INKD_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            INKD_CUDA_CHECK(cudaGraphDestroy(gr));
            fit = final_graph_cache.emplace(fkey, exec).first;
        }
        INKD_CUDA_CHECK(cudaGraphLaunch(fit->second, st));
    } else {
        run_final();
    }
    if (do_ev_prof) INKD_CUDA_CHECK(cudaEventRecord(ev_step_u1, st));

    out_greedy.resize(logit_rows);
    if (out_logits_all) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            out_logits_all,
            d_logits,
            static_cast<size_t>(logit_rows) * UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, st));
    } else if (out_logits_last) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            out_logits_last,
            d_logits + static_cast<size_t>(logit_rows - 1) * UNPADDED_VOCAB,
            UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    if (rows <= MTP_BLOCK && cfg.moe_spin_us > 0) {
        INKD_CUDA_CHECK(cudaEventRecord(final_done_ev, st));
        expert_store.spin_wait_event(final_done_ev, cfg.moe_spin_us);
    } else {
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    if (mtp_verify_mode) {
        std::memcpy(out_mtp_verify, h_mtp_verify_out_pin, static_cast<size_t>(logit_rows) * sizeof(MtpVerifyRowOut));
        for (int i = 0; i < logit_rows; ++i) out_greedy[i] = h_mtp_verify_out_pin[i].argmax_id;
    } else {
        std::memcpy(out_greedy.data(), h_greedy_pin, logit_rows * sizeof(int));
        if (gpu_sample && out_logprobs) {
            out_logprobs->resize(logit_rows);
            std::memcpy(out_logprobs->data(), h_sample_logprob_pin, logit_rows * sizeof(float));
        }
    }
    if (do_ev_prof) {
        auto el = [](cudaEvent_t a, cudaEvent_t b) -> double {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            return static_cast<double>(ms);
        };
        ev_prof.embed_ms += el(ev_step_e0, ev_step_e1);
        for (int l = 0; l < kNumLayers; ++l) {
            ev_prof.front_ms     += el(ev_l[l][0], ev_l[l][1]);
            ev_prof.rot_route_ms += el(ev_l[l][1], ev_l[l][2]);
            ev_prof.vram_moe_ms  += el(ev_l[l][2], ev_l[l][3]);
            ev_prof.stall_gu_ms  += el(ev_l[l][3], ev_l[l][4]);
            ev_prof.ram_gu_ms    += el(ev_l[l][4], ev_l[l][5]);
            ev_prof.stall_dn_ms  += el(ev_l[l][5], ev_l[l][6]);
            ev_prof.ram_dn_ms    += el(ev_l[l][6], ev_l[l][7]);
            ev_prof.promo_ms     += el(ev_l[l][7], ev_l[l][8]);
            ev_prof.tail_ms      += el(ev_l[l][8], ev_l[l][9]);
        }
        ev_prof.unembed_ms += el(ev_step_u0, ev_step_u1);
        ev_prof.host_total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tot0).count();
        ev_prof.calls++;
    }
    }
    add_ms(prof.unembed_ms, tu);

    int r_tel = 0;
    for (int s = 0; s < n_batch_segs; ++s) {
        const int sl = seg_slots[s];
        const int nr = (n_batch_segs == 1) ? (do_layer_major ? lm_G : rows) : seg_nrows[s];
        if (loop_b5_deferred_prefill_tel) {
            slot_last_p_loop[sl] = loop_b5.h_p_loop_pin[r_tel + nr - 1];
            slot_last_loop_action[sl] = 1;
        }
        r_tel += nr;
        slot_pos[sl] += nr;
        if (elastic_bank1_active) {
            elastic_b1.slots[sl].pos = slot_pos[sl];
            elastic_b1.slots[sl].last_p_loop = slot_last_p_loop[sl];
            elastic_b1.slots[sl].last_loop_action = slot_last_loop_action[sl];
        }
        if (sl == 0) cur_pos = slot_pos[0];
    }
    prof.total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tot0).count();
    prof.calls++;
}

int InklingEngine::prefill_slot(int slot, const std::vector<int>& tokens, float* out_logits) {
    if (slot < 0 || slot >= num_slots) {
        throw std::runtime_error("prefill_slot: slot out of range");
    }
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) throw std::runtime_error("Empty tokens in prefill_slot");
    if (elastic_bank1_active) {
        ensure_elastic_slot_capacity(slot, slot_pos[slot] + n + 2);
    } else {
        ensure_kv_capacity(slot_pos[slot] + n);
    }
    const int max_pf_chunk = loop_b5.active ? std::min({cfg.max_batch_rows, loop_b5.rows_cap, b5_max_rows_cap()}) : cfg.max_batch_rows;
    int next_tok = 0;
    std::vector<int> gr;
    for (int i = 0; i < n; i += max_pf_chunk) {
        const int chunk = std::min(max_pf_chunk, n - i);
        const bool is_last = (i + chunk == n);
        int seg_p0 = slot_pos[slot];
        int seg_nr = chunk;
        forward_chunk_impl(
            tokens.data() + i, chunk, /*n_batch_segs=*/1,
            &slot, &seg_p0, &seg_nr,
            /*all_logits=*/false, /*capture_taps=*/false,
            /*gpu_sample=*/false, nullptr,
            gr, nullptr, is_last ? out_logits : nullptr, /*capture_conv_hist=*/false);
        next_tok = gr[0];
    }
    if (static_cast<size_t>(slot) < slot_suffix_indices.size()) {
        slot_suffix_indices[static_cast<size_t>(slot)].push_range(tokens.data(), tokens.size());
    }
    return next_tok;
}

int InklingEngine::prefill_slot(
    int slot, const std::vector<int>& tokens, bool append,
    float temp, float top_p, uint64_t seed, float* out_logprob
) {
    if (slot < 0 || slot >= num_slots) {
        throw std::runtime_error("prefill_slot: slot out of range");
    }
    if (!append) reset_slot(slot);
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) throw std::runtime_error("Empty tokens in prefill_slot");
    if (elastic_bank1_active) {
        ensure_elastic_slot_capacity(slot, slot_pos[slot] + n + 2);
    } else {
        ensure_kv_capacity(slot_pos[slot] + n);
    }
    const int max_pf_chunk = loop_b5.active ? std::min({cfg.max_batch_rows, loop_b5.rows_cap, b5_max_rows_cap()}) : cfg.max_batch_rows;
    int next_tok = 0;
    float last_lp = 0.0f;
    std::vector<int> gr;
    std::vector<float> lps;
    for (int i = 0; i < n; i += max_pf_chunk) {
        const int chunk = std::min(max_pf_chunk, n - i);
        const bool is_last = (i + chunk == n);
        int seg_p0 = slot_pos[slot];
        int seg_nr = chunk;
        SlotSampleParams sp{};
        if (is_last) {
            sp.temp = temp;
            sp.top_p = top_p;
            sp.seed = seed;
            sp.pos = static_cast<uint32_t>(seg_p0 + chunk - 1);
            sp.pad = 0;
        }
        forward_chunk_impl(
            tokens.data() + i, chunk, /*n_batch_segs=*/1,
            &slot, &seg_p0, &seg_nr,
            /*all_logits=*/false, /*capture_taps=*/false,
            /*gpu_sample=*/is_last, is_last ? &sp : nullptr,
            gr, is_last ? &lps : nullptr, nullptr, /*capture_conv_hist=*/false,
            /*n_sample_rows=*/0, /*sample_row_indices=*/nullptr, /*skip_logits=*/!is_last,
            /*allow_h1=*/false, /*out_logits_all=*/nullptr, nullptr, nullptr, false, false, 0,
            nullptr, &seed, nullptr);
        if (is_last && !gr.empty()) next_tok = gr[0];
        if (is_last && !lps.empty()) last_lp = lps[0];
    }
    if (static_cast<size_t>(slot) < slot_suffix_indices.size()) {
        slot_suffix_indices[static_cast<size_t>(slot)].push_range(tokens.data(), tokens.size());
    }
    if (out_logprob) *out_logprob = last_lp;
    return next_tok;
}

void InklingEngine::prefill_slots_batched(
    const std::vector<int>& slots,
    const std::vector<std::vector<int>>& token_lists,
    const std::vector<bool>& appends,
    const std::vector<float>& temps,
    const std::vector<float>& top_ps,
    const std::vector<uint64_t>& seeds,
    std::vector<int>& out_first_toks,
    std::vector<float>& out_lps
) {
    const int K = static_cast<int>(slots.size());
    if (K <= 0 || K > num_slots) {
        throw std::runtime_error("prefill_slots_batched: slots size out of range (1.." + std::to_string(num_slots) + ")");
    }
    if (static_cast<int>(token_lists.size()) != K ||
        static_cast<int>(appends.size()) != K ||
        static_cast<int>(temps.size()) != K ||
        static_cast<int>(top_ps.size()) != K ||
        static_cast<int>(seeds.size()) != K) {
        throw std::runtime_error("prefill_slots_batched: input vector size mismatch");
    }
    bool seen[kMaxSlotsCap] = {};
    int max_need = 0;
    for (int i = 0; i < K; ++i) {
        const int sl = slots[i];
        if (sl < 0 || sl >= num_slots) {
            throw std::runtime_error("prefill_slots_batched: slot out of range (" + std::to_string(sl) + ")");
        }
        if (seen[sl]) {
            throw std::runtime_error("prefill_slots_batched: duplicate slot (" + std::to_string(sl) + ")");
        }
        seen[sl] = true;
        if (token_lists[i].empty()) {
            throw std::runtime_error("prefill_slots_batched: empty token list for slot " + std::to_string(sl));
        }
        if (!appends[i]) reset_slot(sl);
        const int slot_need = slot_pos[sl] + static_cast<int>(token_lists[i].size());
        if (elastic_bank1_active) {
            ensure_elastic_slot_capacity(sl, slot_need + 2);
        }
        max_need = std::max(max_need, slot_need);
    }
    if (!elastic_bank1_active) {
        ensure_kv_capacity(max_need);
    }

    out_first_toks.assign(K, 0);
    out_lps.assign(K, 0.0f);

    if (K == 1) {
        float lp0 = 0.0f;
        out_first_toks[0] = prefill_slot(slots[0], token_lists[0], /*append=*/true, temps[0], top_ps[0], seeds[0], &lp0);
        out_lps[0] = lp0;
        return;
    }

    const int max_pf_chunk = loop_b5.active ? std::min({cfg.max_batch_rows, loop_b5.rows_cap, b5_max_rows_cap()}) : cfg.max_batch_rows;

    // B2 Step A: Deduplicate exact identical cold (!append) prompts via leader prefill + broadcast-sample + FORK_SLOT!
    // Safety: for stochastic B5, require len > MTP_BLOCK so prefill_t2 guarantees deterministic identical final-row logits.
    std::vector<int> active_orig;
    active_orig.reserve(static_cast<size_t>(K));
    std::vector<std::vector<int>> exact_sibs(static_cast<size_t>(K));
    std::vector<bool> is_exact_sib(static_cast<size_t>(K), false);
    for (int i = 0; i < K; ++i) {
        if (is_exact_sib[static_cast<size_t>(i)]) continue;
        active_orig.push_back(i);
        const size_t len_i = token_lists[static_cast<size_t>(i)].size();
        const bool sl_stoch = slot_is_stochastic(slots[static_cast<size_t>(i)]);
        const bool can_dedup_exact = (!appends[static_cast<size_t>(i)]) &&
                                     (len_i >= 64) &&
                                     (!loop_b5.active || !sl_stoch || (cfg.loop_b5_prefill_t2 && len_i > static_cast<size_t>(MTP_BLOCK)));
        if (!can_dedup_exact) continue;
        for (int j = i + 1; j < K; ++j) {
            if (is_exact_sib[static_cast<size_t>(j)] || appends[static_cast<size_t>(j)]) continue;
            if (token_lists[static_cast<size_t>(j)] == token_lists[static_cast<size_t>(i)]) {
                exact_sibs[static_cast<size_t>(i)].push_back(j);
                is_exact_sib[static_cast<size_t>(j)] = true;
            }
        }
    }

    std::vector<size_t> offsets(static_cast<size_t>(K), 0);

    // B2 Step B: Deduplicate partial shared cold prefixes (>= 256 tokens) across distinct cold leaders via skip-logits prefill + FORK_SLOT!
    constexpr size_t kMinSharedPrefix = 256;
    std::vector<bool> cold_avail(static_cast<size_t>(K), false);
    for (int oi : active_orig) {
        if (!appends[static_cast<size_t>(oi)] && token_lists[static_cast<size_t>(oi)].size() > kMinSharedPrefix) {
            cold_avail[static_cast<size_t>(oi)] = true;
        }
    }
    while (true) {
        size_t best_lcp = 0;
        int best_a = -1, best_b = -1;
        for (size_t ai = 0; ai < active_orig.size(); ++ai) {
            const int a = active_orig[ai];
            if (!cold_avail[static_cast<size_t>(a)]) continue;
            const auto& va = token_lists[static_cast<size_t>(a)];
            for (size_t bi = ai + 1; bi < active_orig.size(); ++bi) {
                const int b = active_orig[bi];
                if (!cold_avail[static_cast<size_t>(b)]) continue;
                const auto& vb = token_lists[static_cast<size_t>(b)];
                const size_t lim = std::min(va.size(), vb.size()) - 1;  // keep >= 1 suffix token
                if (lim < kMinSharedPrefix || lim <= best_lcp) continue;
                size_t lcp = 0;
                while (lcp < lim && va[lcp] == vb[lcp]) ++lcp;
                if (lcp >= kMinSharedPrefix && lcp > best_lcp) {
                    best_lcp = lcp;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (best_a < 0) break;
        // Collect all remaining cold leaders matching [0..best_lcp)
        std::vector<int> cluster;
        cluster.push_back(best_a);
        cluster.push_back(best_b);
        const auto& vref = token_lists[static_cast<size_t>(best_a)];
        for (int oi : active_orig) {
            if (oi == best_a || oi == best_b || !cold_avail[static_cast<size_t>(oi)]) continue;
            const auto& vc = token_lists[static_cast<size_t>(oi)];
            if (vc.size() > best_lcp && std::equal(vref.begin(), vref.begin() + static_cast<ptrdiff_t>(best_lcp), vc.begin())) {
                cluster.push_back(oi);
            }
        }
        const int lead_oi = cluster[0];
        const int lead_sl = slots[static_cast<size_t>(lead_oi)];
        std::vector<int> dummy_toks;
        for (size_t off = 0; off < best_lcp; off += static_cast<size_t>(max_pf_chunk)) {
            const int ch = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_pf_chunk), best_lcp - off));
            int seg_p0 = slot_pos[lead_sl];
            int seg_nr = ch;
            uint64_t sd = seeds[static_cast<size_t>(lead_oi)];
            forward_chunk_impl(
                vref.data() + off, ch, /*n_batch_segs=*/1,
                &lead_sl, &seg_p0, &seg_nr,
                /*all_logits=*/false, /*capture_taps=*/false,
                /*gpu_sample=*/false, nullptr,
                dummy_toks, nullptr, nullptr, /*capture_conv_hist=*/false,
                /*n_sample_rows=*/0, nullptr, /*skip_logits=*/true,
                /*allow_h1=*/false, nullptr, nullptr, nullptr, false, false, 0,
                nullptr, &sd, nullptr);
        }
        if (static_cast<size_t>(lead_sl) < slot_suffix_indices.size()) {
            slot_suffix_indices[static_cast<size_t>(lead_sl)].push_range(vref.data(), best_lcp);
        }
        for (size_t ci = 1; ci < cluster.size(); ++ci) {
            fork_slot(lead_sl, slots[static_cast<size_t>(cluster[ci])]);
        }
        for (int oi : cluster) {
            offsets[static_cast<size_t>(oi)] = best_lcp;
            cold_avail[static_cast<size_t>(oi)] = false;
        }
    }

    // B2 Step C: Unified chunked forward over active leaders; right-to-left broadcast-sample + FORK_SLOT on completion!
    std::vector<int> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(max_pf_chunk));
    std::vector<int> chunk_toks;
    std::vector<float> chunk_lps;

    while (true) {
        flat_tokens.clear();
        int seg_slots[kMaxSlotsCap];
        int seg_pos0[kMaxSlotsCap];
        int seg_nrows[kMaxSlotsCap];
        uint64_t seg_seeds[kMaxSlotsCap];
        int sample_orig_idx[kMaxSlotsCap];
        int sample_row_idx[kMaxSlotsCap];
        SlotSampleParams sp[kMaxSlotsCap];
        int n_segs = 0;
        int n_samp = 0;
        int budget = max_pf_chunk;
        int row_cursor = 0;

        for (int oi : active_orig) {
            if (budget <= 0) break;
            const size_t rem = token_lists[static_cast<size_t>(oi)].size() - offsets[static_cast<size_t>(oi)];
            if (rem == 0) continue;
            const int take = static_cast<int>(std::min<size_t>(rem, static_cast<size_t>(budget)));
            const int sl = slots[static_cast<size_t>(oi)];
            const int p0 = slot_pos[sl];
            seg_slots[n_segs] = sl;
            seg_pos0[n_segs] = p0;
            seg_nrows[n_segs] = take;
            seg_seeds[n_segs] = seeds[static_cast<size_t>(oi)];
            flat_tokens.insert(flat_tokens.end(),
                               token_lists[static_cast<size_t>(oi)].begin() + static_cast<ptrdiff_t>(offsets[static_cast<size_t>(oi)]),
                               token_lists[static_cast<size_t>(oi)].begin() + static_cast<ptrdiff_t>(offsets[static_cast<size_t>(oi)] + take));
            offsets[static_cast<size_t>(oi)] += static_cast<size_t>(take);
            if (offsets[static_cast<size_t>(oi)] == token_lists[static_cast<size_t>(oi)].size()) {
                sample_orig_idx[n_samp] = oi;
                sample_row_idx[n_samp] = row_cursor + take - 1;
                sp[n_samp] = SlotSampleParams{
                    temps[static_cast<size_t>(oi)], top_ps[static_cast<size_t>(oi)],
                    seeds[static_cast<size_t>(oi)], static_cast<uint32_t>(p0 + take - 1), 0u};
                ++n_samp;
            }
            row_cursor += take;
            budget -= take;
            ++n_segs;
        }
        if (n_segs == 0) break;

        forward_chunk_impl(
            flat_tokens.data(), row_cursor, n_segs,
            seg_slots, seg_pos0, seg_nrows,
            /*all_logits=*/false, /*capture_taps=*/false,
            /*gpu_sample=*/(n_samp > 0), (n_samp > 0) ? sp : nullptr,
            chunk_toks, (n_samp > 0) ? &chunk_lps : nullptr,
            nullptr, /*capture_conv_hist=*/false,
            /*n_sample_rows=*/n_samp,
            /*sample_row_indices=*/(n_samp > 0) ? sample_row_idx : nullptr,
            /*skip_logits=*/(n_samp == 0),
            /*allow_h1=*/false, nullptr, nullptr, nullptr, false, false, 0,
            nullptr, seg_seeds, nullptr);

        if (!slot_suffix_indices.empty()) {
            int rc_off = 0;
            for (int s = 0; s < n_segs; ++s) {
                const int sl = seg_slots[s];
                if (static_cast<size_t>(sl) < slot_suffix_indices.size()) {
                    slot_suffix_indices[static_cast<size_t>(sl)].push_range(
                        flat_tokens.data() + rc_off, static_cast<size_t>(seg_nrows[s]));
                }
                rc_off += seg_nrows[s];
            }
        }

        bool any_finished_has_sibs = false;
        for (int j = 0; j < n_samp; ++j) {
            const int oi = sample_orig_idx[j];
            out_first_toks[static_cast<size_t>(oi)] = chunk_toks[static_cast<size_t>(j)];
            out_lps[static_cast<size_t>(oi)] = chunk_lps[static_cast<size_t>(j)];
            if (!exact_sibs[static_cast<size_t>(oi)].empty()) any_finished_has_sibs = true;
        }

        // Right-to-left lossless broadcast-sample from d_logits[0..n_samp-1] + FORK_SLOT for finished exact-duplicate groups!
        if (any_finished_has_sibs) {
            int dst_off[kMaxSlotsCap];
            int total_g = 0;
            for (int j = 0; j < n_samp; ++j) {
                dst_off[j] = total_g;
                total_g += 1 + static_cast<int>(exact_sibs[static_cast<size_t>(sample_orig_idx[j])].size());
            }
            cudaStream_t st = compute_stream;
            // Guaranteed overlap-free: dst_off[j] >= j for all j since every group has size >= 1!
            for (int j = n_samp - 1; j >= 0; --j) {
                const int gsz = 1 + static_cast<int>(exact_sibs[static_cast<size_t>(sample_orig_idx[j])].size());
                for (int d = dst_off[j] + gsz - 1; d >= dst_off[j]; --d) {
                    if (d != j) {
                        INKD_CUDA_CHECK(cudaMemcpyAsync(
                            d_logits + static_cast<size_t>(d) * UNPADDED_VOCAB,
                            d_logits + static_cast<size_t>(j) * UNPADDED_VOCAB,
                            static_cast<size_t>(UNPADDED_VOCAB) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st));
                    }
                }
            }
            int row_to_orig[kMaxSlotsCap];
            int cur = 0;
            for (int j = 0; j < n_samp; ++j) {
                const int oi = sample_orig_idx[j];
                const uint32_t pos_last = static_cast<uint32_t>(slot_pos[slots[static_cast<size_t>(oi)]] - 1);
                h_sample_params_pin[cur] = SlotSampleParams{
                    temps[static_cast<size_t>(oi)], top_ps[static_cast<size_t>(oi)],
                    seeds[static_cast<size_t>(oi)], pos_last, 0u};
                row_to_orig[cur++] = oi;
                for (int sib_oi : exact_sibs[static_cast<size_t>(oi)]) {
                    h_sample_params_pin[cur] = SlotSampleParams{
                        temps[static_cast<size_t>(sib_oi)], top_ps[static_cast<size_t>(sib_oi)],
                        seeds[static_cast<size_t>(sib_oi)], pos_last, 0u};
                    row_to_orig[cur++] = sib_oi;
                }
            }
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_params, h_sample_params_pin,
                static_cast<size_t>(total_g) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
            launch_ink_sample_batched_fast(
                d_logits, UNPADDED_VOCAB, total_g, d_sample_params, d_sample_scratch,
                d_top1_id, d_sample_logprob, st);
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_greedy_pin, d_top1_id, static_cast<size_t>(total_g) * sizeof(int), cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_sample_logprob_pin, d_sample_logprob, static_cast<size_t>(total_g) * sizeof(float), cudaMemcpyDeviceToHost, st));
            for (int j = 0; j < n_samp; ++j) {
                const int oi = sample_orig_idx[j];
                const int lead_sl = slots[static_cast<size_t>(oi)];
                for (int sib_oi : exact_sibs[static_cast<size_t>(oi)]) {
                    fork_slot(lead_sl, slots[static_cast<size_t>(sib_oi)]);
                }
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            for (int r = 0; r < total_g; ++r) {
                const int orig = row_to_orig[r];
                out_first_toks[static_cast<size_t>(orig)] = h_greedy_pin[r];
                out_lps[static_cast<size_t>(orig)] = h_sample_logprob_pin[r];
            }
        }
    }
}

void InklingEngine::sample_last_logits_broadcast(
    int G,
    const std::vector<float>& temps,
    const std::vector<float>& top_ps,
    const std::vector<uint64_t>& seeds,
    uint32_t pos,
    std::vector<int>& out_tokens,
    std::vector<float>& out_logprobs
) {
    if (G <= 0 || G > kMaxSlotsCap) throw std::runtime_error("sample_last_logits_broadcast: invalid G");
    if (static_cast<int>(temps.size()) != G || static_cast<int>(top_ps.size()) != G || static_cast<int>(seeds.size()) != G) {
        throw std::runtime_error("sample_last_logits_broadcast: parameter vector size mismatch");
    }
    cudaStream_t st = compute_stream;
    for (int b = 1; b < G; ++b) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            d_logits + static_cast<size_t>(b) * UNPADDED_VOCAB,
            d_logits,
            static_cast<size_t>(UNPADDED_VOCAB) * sizeof(float),
            cudaMemcpyDeviceToDevice, st));
    }
    for (int b = 0; b < G; ++b) {
        h_sample_params_pin[b] = SlotSampleParams{temps[b], top_ps[b], seeds[b], pos, 0u};
    }
    INKD_CUDA_CHECK(cudaMemcpyAsync(
        d_sample_params, h_sample_params_pin,
        static_cast<size_t>(G) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
    launch_ink_sample_batched_fast(
        d_logits, UNPADDED_VOCAB, G, d_sample_params, d_sample_scratch,
        d_top1_id, d_sample_logprob, st);
    INKD_CUDA_CHECK(cudaMemcpyAsync(h_greedy_pin, d_top1_id, static_cast<size_t>(G) * sizeof(int), cudaMemcpyDeviceToHost, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(h_sample_logprob_pin, d_sample_logprob, static_cast<size_t>(G) * sizeof(float), cudaMemcpyDeviceToHost, st));
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    out_tokens.resize(G);
    out_logprobs.resize(G);
    std::memcpy(out_tokens.data(), h_greedy_pin, static_cast<size_t>(G) * sizeof(int));
    std::memcpy(out_logprobs.data(), h_sample_logprob_pin, static_cast<size_t>(G) * sizeof(float));
}

void InklingEngine::decode_step_batch(
    const std::vector<int>& active_slots,
    const std::vector<int>& token_ids,
    const std::vector<float>& temps,
    const std::vector<float>& top_ps,
    const std::vector<uint64_t>& seeds,
    std::vector<int>& out_next_tokens,
    std::vector<float>& out_logprobs
) {
    const int B = static_cast<int>(active_slots.size());
    if (B <= 0 || B > num_slots) {
        throw std::runtime_error("decode_step_batch: active_slots size out of range (1.." + std::to_string(num_slots) + ")");
    }
    if (static_cast<int>(token_ids.size()) != B ||
        static_cast<int>(temps.size()) != B ||
        static_cast<int>(top_ps.size()) != B ||
        static_cast<int>(seeds.size()) != B) {
        throw std::runtime_error("decode_step_batch: input vector size mismatch");
    }
    int seg_slots[kMaxSlotsCap];
    int seg_pos0[kMaxSlotsCap];
    int seg_nrows[kMaxSlotsCap];
    SlotSampleParams sp[kMaxSlotsCap];
    bool seen[kMaxSlotsCap] = {};
    int max_need = 0;
    for (int b = 0; b < B; ++b) {
        const int sl = active_slots[b];
        if (sl < 0 || sl >= num_slots) {
            throw std::runtime_error("decode_step_batch: slot_id out of range (" + std::to_string(sl) + ")");
        }
        if (seen[sl]) {
            throw std::runtime_error("decode_step_batch: duplicate slot_id in batch (" + std::to_string(sl) + ")");
        }
        seen[sl] = true;
        if (elastic_bank1_active) {
            ensure_elastic_slot_capacity(sl, slot_pos[sl] + 2);
        }
        max_need = std::max(max_need, slot_pos[sl] + 1);
        seg_slots[b] = sl;
        seg_pos0[b] = slot_pos[sl];
        seg_nrows[b] = 1;
        sp[b] = SlotSampleParams{temps[b], top_ps[b], seeds[b], static_cast<uint32_t>(slot_pos[sl]), 0u};
    }
    if (!elastic_bank1_active) {
        ensure_kv_capacity(max_need);
    }
    forward_chunk_impl(
        token_ids.data(), B, /*n_batch_segs=*/B,
        seg_slots, seg_pos0, seg_nrows,
        /*all_logits=*/true, /*capture_taps=*/false,
        /*gpu_sample=*/true, sp,
        out_next_tokens, &out_logprobs, nullptr, /*capture_conv_hist=*/false);
    if (!slot_suffix_indices.empty()) {
        for (int b = 0; b < B; ++b) {
            const int sl = active_slots[b];
            if (static_cast<size_t>(sl) < slot_suffix_indices.size()) {
                slot_suffix_indices[static_cast<size_t>(sl)].push(token_ids[b]);
            }
        }
    }
}

void InklingEngine::decode_step_batch(const std::vector<BatchStepInput>& reqs, std::vector<BatchStepOutput>& out) {
    const int B = static_cast<int>(reqs.size());
    std::vector<int> slots(B), toks(B);
    std::vector<float> temps(B), top_ps(B);
    std::vector<uint64_t> seeds(B);
    for (int b = 0; b < B; ++b) {
        slots[b] = reqs[b].slot_id;
        toks[b] = reqs[b].token_id;
        temps[b] = reqs[b].temp;
        top_ps[b] = reqs[b].top_p;
        seeds[b] = reqs[b].seed;
    }
    std::vector<int> next_toks;
    std::vector<float> lps;
    decode_step_batch(slots, toks, temps, top_ps, seeds, next_toks, lps);
    out.resize(B);
    for (int b = 0; b < B; ++b) {
        out[b].next_token = next_toks[b];
        out[b].logprob = lps[b];
        out[b].p_loop = slot_last_p_loop[slots[b]];
        out[b].loop_action = slot_last_loop_action[slots[b]];
    }
}

// B1: Unified Mixed Prefill + Decode 48L EXL3 sweep (piggybacks waiting prefill/tool-delta chunks onto active decode slots!)
void InklingEngine::step_mixed(const std::vector<MixedSegment>& segs, std::vector<MixedStepResult>& out) {
    const int S = static_cast<int>(segs.size());
    if (S <= 0 || S > num_slots) {
        throw std::runtime_error("step_mixed: segment count out of range (1.." + std::to_string(num_slots) + ")");
    }
    bool all_decode = true;
    for (int i = 0; i < S; ++i) {
        if (!segs[i].is_decode || !segs[i].append || !segs[i].sample_last || segs[i].tokens.size() != 1) {
            all_decode = false;
            break;
        }
    }
    if (all_decode) {
        // Pure decode degenerate case: stay 100% on CUDA-graphed decode_step_batch fast path!
        std::vector<int> slots(S), toks(S);
        std::vector<float> temps(S), top_ps(S);
        std::vector<uint64_t> seeds(S);
        for (int i = 0; i < S; ++i) {
            slots[i] = segs[i].slot_id;
            toks[i] = segs[i].tokens[0];
            temps[i] = segs[i].temp;
            top_ps[i] = segs[i].top_p;
            seeds[i] = segs[i].seed;
        }
        std::vector<int> next_toks;
        std::vector<float> lps;
        decode_step_batch(slots, toks, temps, top_ps, seeds, next_toks, lps);
        out.resize(S);
        for (int i = 0; i < S; ++i) {
            const int sl = slots[i];
            out[i] = MixedStepResult{
                sl, slot_pos[sl], true, next_toks[i], lps[i],
                slot_last_p_loop[sl], slot_last_loop_action[sl]};
        }
        return;
    }

    const int max_step_rows = loop_b5.active ? std::min({cfg.max_batch_rows, loop_b5.rows_cap, b5_max_rows_cap()}) : cfg.max_batch_rows;
    bool seen[kMaxSlotsCap] = {};
    int total_rows = 0;
    int max_need = 0;
    for (int i = 0; i < S; ++i) {
        const int sl = segs[i].slot_id;
        if (sl < 0 || sl >= num_slots) {
            throw std::runtime_error("step_mixed: slot_id out of range (" + std::to_string(sl) + ")");
        }
        if (seen[sl]) {
            throw std::runtime_error("step_mixed: duplicate slot_id (" + std::to_string(sl) + ")");
        }
        seen[sl] = true;
        if (segs[i].tokens.empty()) {
            throw std::runtime_error("step_mixed: empty tokens for slot " + std::to_string(sl));
        }
        if (!segs[i].append) reset_slot(sl);
        const int nr = static_cast<int>(segs[i].tokens.size());
        total_rows += nr;
        const int slot_need = slot_pos[sl] + nr;
        if (elastic_bank1_active) {
            ensure_elastic_slot_capacity(sl, slot_need + 2);
        }
        max_need = std::max(max_need, slot_need);
    }
    if (total_rows > max_step_rows) {
        throw std::runtime_error("step_mixed: total_rows=" + std::to_string(total_rows) +
                                 " exceeds max_step_rows=" + std::to_string(max_step_rows));
    }
    if (!elastic_bank1_active) {
        ensure_kv_capacity(max_need);
    }

    std::vector<int> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(total_rows));
    int seg_slots[kMaxSlotsCap];
    int seg_pos0[kMaxSlotsCap];
    int seg_nrows[kMaxSlotsCap];
    uint8_t seg_is_dec[kMaxSlotsCap];
    uint64_t seg_seeds[kMaxSlotsCap];
    int sample_orig_idx[kMaxSlotsCap];
    int sample_row_idx[kMaxSlotsCap];
    SlotSampleParams sp[kMaxSlotsCap];
    int n_samp = 0;
    int row_cursor = 0;
    for (int i = 0; i < S; ++i) {
        const int sl = segs[i].slot_id;
        const int nr = static_cast<int>(segs[i].tokens.size());
        const int p0 = slot_pos[sl];
        seg_slots[i] = sl;
        seg_pos0[i] = p0;
        seg_nrows[i] = nr;
        seg_is_dec[i] = segs[i].is_decode ? 1u : 0u;
        seg_seeds[i] = segs[i].seed;
        flat_tokens.insert(flat_tokens.end(), segs[i].tokens.begin(), segs[i].tokens.end());
        if (segs[i].sample_last) {
            sample_orig_idx[n_samp] = i;
            sample_row_idx[n_samp] = row_cursor + nr - 1;
            sp[n_samp] = SlotSampleParams{
                segs[i].temp, segs[i].top_p, segs[i].seed, static_cast<uint32_t>(p0 + nr - 1), 0u};
            ++n_samp;
        }
        row_cursor += nr;
    }

    std::vector<int> samp_toks;
    std::vector<float> samp_lps;
    forward_chunk_impl(
        flat_tokens.data(), total_rows, S,
        seg_slots, seg_pos0, seg_nrows,
        /*all_logits=*/false, /*capture_taps=*/false,
        /*gpu_sample=*/(n_samp > 0), (n_samp > 0) ? sp : nullptr,
        samp_toks, (n_samp > 0) ? &samp_lps : nullptr,
        nullptr, /*capture_conv_hist=*/false,
        /*n_sample_rows=*/n_samp,
        /*sample_row_indices=*/(n_samp > 0) ? sample_row_idx : nullptr,
        /*skip_logits=*/(n_samp == 0),
        /*allow_h1=*/false, nullptr, nullptr, nullptr, false, false, 0,
        seg_is_dec, seg_seeds, nullptr);

    if (!slot_suffix_indices.empty()) {
        for (int i = 0; i < S; ++i) {
            const int sl = segs[i].slot_id;
            if (static_cast<size_t>(sl) < slot_suffix_indices.size()) {
                slot_suffix_indices[static_cast<size_t>(sl)].push_range(
                    segs[i].tokens.data(), segs[i].tokens.size());
            }
        }
    }

    out.assign(static_cast<size_t>(S), MixedStepResult{});
    for (int i = 0; i < S; ++i) {
        const int sl = segs[i].slot_id;
        out[static_cast<size_t>(i)].slot_id = sl;
        out[static_cast<size_t>(i)].pos = slot_pos[sl];
        out[static_cast<size_t>(i)].sampled = false;
        out[static_cast<size_t>(i)].next_token = -1;
        out[static_cast<size_t>(i)].logprob = 0.0f;
        out[static_cast<size_t>(i)].p_loop = slot_last_p_loop[sl];
        out[static_cast<size_t>(i)].loop_action = slot_last_loop_action[sl];
    }
    for (int j = 0; j < n_samp; ++j) {
        const int i = sample_orig_idx[j];
        out[static_cast<size_t>(i)].sampled = true;
        out[static_cast<size_t>(i)].next_token = samp_toks[static_cast<size_t>(j)];
        out[static_cast<size_t>(i)].logprob = samp_lps[static_cast<size_t>(j)];
    }
}

// B3: Multi-slot (B>1) lossless Batched Suffix Copy-Draft speculative decode with 100% EXACT target logprobs & B5 halt state!
void InklingEngine::decode_step_batch_spec(
    const std::vector<BatchSpecSlotInput>& reqs,
    int eos_id,
    std::vector<BatchSpecSlotOutput>& out
) {
    const int B = static_cast<int>(reqs.size());
    if (B <= 0 || B > num_slots) {
        throw std::runtime_error("decode_step_batch_spec: reqs size out of range (1.." + std::to_string(num_slots) + ")");
    }
    const bool spec_ready = ((num_slots > 1) || elastic_bank1_active) && cfg.batch_suffix_draft &&
                            !slot_suffix_indices.empty() && d_conv_bak_buf && d_conv_hist_buf &&
                            d_batch_verify_out && h_batch_verify_out_pin && d_conv_rewind_reqs;
    const int max_k = std::max(1, std::min(6, cfg.batch_spec_depth));
    std::vector<std::vector<int>> drafts(static_cast<size_t>(B));
    std::vector<int> match_ns(static_cast<size_t>(B), 0);
    int total_drafts = 0;

    if (spec_ready) {
        int rem_budget = kBatchSpecMaxRows - B;
        for (int b = 0; b < B && rem_budget > 0; ++b) {
            const int sl = reqs[static_cast<size_t>(b)].slot_id;
            if (sl < 0 || sl >= num_slots) {
                throw std::runtime_error("decode_step_batch_spec: slot_id out of range (" + std::to_string(sl) + ")");
            }
            const int rem_ctx = std::max(0, max_context_limit - slot_pos[sl] - 2);
            const int rem_emit = std::max(0, reqs[static_cast<size_t>(b)].max_emit - 1);
            const int want = std::min({max_k, rem_ctx, rem_emit, rem_budget});
            if (want <= 0) continue;
            std::vector<int> cand;
            const int mn = slot_suffix_indices[static_cast<size_t>(sl)].lookup_ex(
                reqs[static_cast<size_t>(b)].token_id, want, cand, nullptr);
            if (mn >= 4 && !cand.empty()) {
                // Only draft when suffix match is strong enough (or policy approves)
                if (mn >= 8 || slot_suffix_policies[static_cast<size_t>(sl)].expected_copy(mn, static_cast<int>(cand.size())) >= 0.45) {
                    drafts[static_cast<size_t>(b)] = std::move(cand);
                    match_ns[static_cast<size_t>(b)] = mn;
                    const int dsz = static_cast<int>(drafts[static_cast<size_t>(b)].size());
                    total_drafts += dsz;
                    rem_budget -= dsz;
                }
            }
        }
    }

    if (total_drafts == 0) {
        // Zero suffix matches across all active slots -> zero-overhead CUDA-graphed decode_step_batch fast path!
        std::vector<int> slots(B), toks(B);
        std::vector<float> temps(B), top_ps(B);
        std::vector<uint64_t> seeds(B);
        for (int b = 0; b < B; ++b) {
            slots[b] = reqs[b].slot_id;
            toks[b] = reqs[b].token_id;
            temps[b] = reqs[b].temp;
            top_ps[b] = reqs[b].top_p;
            seeds[b] = reqs[b].seed;
        }
        std::vector<int> next_toks;
        std::vector<float> lps;
        decode_step_batch(slots, toks, temps, top_ps, seeds, next_toks, lps);
        out.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            const int sl = slots[b];
            auto& ob = out[static_cast<size_t>(b)];
            ob.slot_id = sl;
            ob.tokens = {next_toks[static_cast<size_t>(b)]};
            ob.logprobs = {lps[static_cast<size_t>(b)]};
            ob.committed_tokens = {toks[static_cast<size_t>(b)]};
            if (loop_b5.active) {
                ob.p_loops = {slot_last_p_loop[sl]};
                ob.loop_actions = {slot_last_loop_action[sl]};
            } else {
                ob.p_loops.clear();
                ob.loop_actions.clear();
            }
        }
        return;
    }

    bool seen[kMaxSlotsCap] = {};
    int seg_slots[kMaxSlotsCap];
    int seg_pos0[kMaxSlotsCap];
    int seg_nrows[kMaxSlotsCap];
    int seg_row0[kMaxSlotsCap];
    uint8_t seg_is_dec[kMaxSlotsCap];
    uint64_t seg_seeds[kMaxSlotsCap];
    int max_need = 0;
    int total_rows = 0;
    for (int b = 0; b < B; ++b) {
        const int sl = reqs[b].slot_id;
        if (sl < 0 || sl >= num_slots) throw std::runtime_error("decode_step_batch_spec: slot out of range");
        if (seen[sl]) throw std::runtime_error("decode_step_batch_spec: duplicate slot");
        seen[sl] = true;
        const int nr = 1 + static_cast<int>(drafts[static_cast<size_t>(b)].size());
        seg_slots[b] = sl;
        seg_pos0[b] = slot_pos[sl];
        seg_nrows[b] = nr;
        seg_row0[b] = total_rows;
        seg_is_dec[b] = 1u;
        seg_seeds[b] = reqs[b].seed;
        max_need = std::max(max_need, slot_pos[sl] + nr);
        total_rows += nr;
    }
    if (elastic_bank1_active) {
        for (int b = 0; b < B; ++b) {
            ensure_elastic_slot_capacity(seg_slots[b], seg_pos0[b] + seg_nrows[b] + 2);
        }
    } else {
        ensure_kv_capacity(max_need);
    }

    std::vector<int> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(total_rows));
    std::vector<SlotSampleParams> row_sp(static_cast<size_t>(total_rows));
    std::vector<int> row_drafts(static_cast<size_t>(total_rows), -1);
    for (int b = 0; b < B; ++b) {
        const int p0 = seg_pos0[b];
        const int r0 = seg_row0[b];
        const int nd = static_cast<int>(drafts[static_cast<size_t>(b)].size());
        flat_tokens.push_back(reqs[b].token_id);
        for (int d : drafts[static_cast<size_t>(b)]) flat_tokens.push_back(d);
        for (int k = 0; k <= nd; ++k) {
            row_sp[static_cast<size_t>(r0 + k)] = SlotSampleParams{
                reqs[b].temp, reqs[b].top_p, reqs[b].seed, static_cast<uint32_t>(p0 + k), 0u};
            row_drafts[static_cast<size_t>(r0 + k)] = (k < nd) ? drafts[static_cast<size_t>(b)][static_cast<size_t>(k)] : -1;
        }
    }

    backup_conv_states();
    std::vector<int> dummy_greedy;
    std::vector<BatchVerifyRowOut> verify_out(static_cast<size_t>(total_rows));
    forward_chunk_impl(
        flat_tokens.data(), total_rows, B,
        seg_slots, seg_pos0, seg_nrows,
        /*all_logits=*/true, /*capture_taps=*/false,
        /*gpu_sample=*/false, row_sp.data(),
        dummy_greedy, nullptr, nullptr, /*capture_conv_hist=*/true,
        /*n_sample_rows=*/0, nullptr, /*skip_logits=*/false,
        /*allow_h1=*/false, nullptr, row_drafts.data(), nullptr, false, false, 0,
        seg_is_dec, seg_seeds, verify_out.data());

    // Exact lossless one-hot rejection sampling + exact target logprobs + exact B5 (p_loop, loop_action)!
    out.resize(static_cast<size_t>(B));
    int n_rewinds = 0;
    for (int b = 0; b < B; ++b) {
        const int sl = seg_slots[b];
        const int p0 = seg_pos0[b];
        const int r0 = seg_row0[b];
        const int nr = seg_nrows[b];
        const int nd = nr - 1;
        const int max_e = std::max(1, reqs[b].max_emit);
        auto& ob = out[static_cast<size_t>(b)];
        ob.slot_id = sl;
        ob.tokens.clear();
        ob.logprobs.clear();
        ob.p_loops.clear();
        ob.loop_actions.clear();
        ob.committed_tokens.clear();

        auto push_emit = [&](int tok, float lp, int row_idx) {
            ob.tokens.push_back(tok);
            ob.logprobs.push_back(lp);
            if (loop_b5.active) {
                ob.p_loops.push_back(loop_b5.h_p_loop_pin[row_idx]);
                ob.loop_actions.push_back(loop_b5.h_action_pin[row_idx] != 0u ? 1u : 0u);
            }
        };

        int n_keep = 1;  // row 0 (anchor token) is always committed
        int acc_drafts = 0;
        int tested_drafts = 0;
        bool rejected = false;

        if (nd == 0) {
            const auto& vo = verify_out[static_cast<size_t>(r0)];
            push_emit(vo.full_id, vo.lp_full, r0);
        } else {
            for (int k = 0; k < nd; ++k) {
                const int r = r0 + k;
                const int d = drafts[static_cast<size_t>(b)][static_cast<size_t>(k)];
                const auto& vo = verify_out[static_cast<size_t>(r)];
                uint64_t z = reqs[b].seed
                    ^ (static_cast<uint64_t>(sl) * 0x9E3779B97F4A7C15ull)
                    ^ (static_cast<uint64_t>(p0 + k) * 0xBF58476D1CE4E5B9ull)
                    ^ 0xA5A5A5A5A5A5A5A5ull;
                z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull;
                z ^= z >> 27; z *= 0x94D049BB133111EBull;
                z ^= z >> 31;
                const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
                tested_drafts++;
                if (u < static_cast<double>(vo.p_draft)) {
                    push_emit(d, vo.lp_draft, r);
                    acc_drafts++;
                    if ((eos_id >= 0 && d == eos_id) || static_cast<int>(ob.tokens.size()) >= max_e) {
                        break;
                    }
                    if (n_keep < nr) n_keep++;
                } else {
                    push_emit(vo.residual_id, vo.lp_residual, r);
                    rejected = true;
                    break;
                }
            }
            if (!rejected &&
                acc_drafts == nd &&
                n_keep == nr &&
                static_cast<int>(ob.tokens.size()) < max_e &&
                (ob.tokens.empty() || eos_id < 0 || ob.tokens.back() != eos_id)) {
                const int r_bon = r0 + nd;
                const auto& vo_bon = verify_out[static_cast<size_t>(r_bon)];
                push_emit(vo_bon.full_id, vo_bon.lp_full, r_bon);
            }
            spec_stats.copy_steps++;
            spec_stats.copy_drafted += static_cast<uint64_t>(nd);
            spec_stats.copy_accepted += static_cast<uint64_t>(acc_drafts);
            slot_suffix_policies[static_cast<size_t>(sl)].observe_copy(
                match_ns[static_cast<size_t>(b)], static_cast<size_t>(acc_drafts), static_cast<size_t>(tested_drafts));
        }

        // Record exact committed tokens (length n_keep) & mirror B5 last telemetry
        ob.committed_tokens.assign(
            flat_tokens.begin() + r0,
            flat_tokens.begin() + r0 + n_keep);
        if (static_cast<size_t>(sl) < slot_suffix_indices.size()) {
            slot_suffix_indices[static_cast<size_t>(sl)].push_range(
                ob.committed_tokens.data(), ob.committed_tokens.size());
        }
        if (loop_b5.active && !ob.p_loops.empty()) {
            slot_last_p_loop[sl] = ob.p_loops.back();
            slot_last_loop_action[sl] = ob.loop_actions.back();
        }
        if (n_keep < nr) {
            h_conv_rewind_reqs_pin[n_rewinds++] = make_int4(sl, r0, n_keep, 0);
            slot_pos[sl] = p0 + n_keep;
            if (elastic_bank1_active) elastic_b1.slots[sl].pos = slot_pos[sl];
            if (sl == 0) cur_pos = slot_pos[0];
            const int wb_kept = std::max(0, (p0 + n_keep - 1 - 32) / kDsaPrefixBlk);
            for (int g = 0; g < 8; ++g) {
                if (slot_dsa_blks_done[sl][g] > wb_kept) {
                    slot_dsa_blks_done[sl][g] = wb_kept;
                    if (elastic_bank1_active) elastic_b1.slots[sl].dsa_blks_done[g] = wb_kept;
                    if (sl == 0) dsa_prefix_blks_done[g] = wb_kept;
                }
            }
        }
    }

    if (n_rewinds > 0) {
        cudaStream_t st = compute_stream;
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            d_conv_rewind_reqs, h_conv_rewind_reqs_pin,
            static_cast<size_t>(n_rewinds) * sizeof(int4), cudaMemcpyHostToDevice, st));
        dim3 grd((H + 127) / 128, kNumLayers * 4, n_rewinds);
        ink_conv_rewind_batched<<<grd, 128, 0, st>>>(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites),
            reinterpret_cast<const char*>(d_conv_bak_buf),
            reinterpret_cast<const char*>(d_conv_hist_buf),
            d_conv_rewind_reqs, kNumLayers * 4, n_rewinds);
        INKD_CUDA_CHECK(cudaGetLastError());
    }
}

int InklingEngine::prefill(const std::vector<int>& prompt_tokens, float* out_logits_last) {
    reset_state();
    if (global_ring > kv_init_ring && static_cast<int>(prompt_tokens.size()) + 4096 < kv_init_ring) {
        maybe_shrink_kv_to_init();
    }
    return prefill_continue(prompt_tokens, out_logits_last);
}

int InklingEngine::prefill_continue(const std::vector<int>& suffix_tokens, float* out_logits_last, bool skip_mtp_absorb, bool allow_skip_l47_tail) {
    int n = static_cast<int>(suffix_tokens.size());
    if (n <= 0) throw std::runtime_error("Empty suffix_tokens in prefill_continue");
    ensure_kv_capacity(cur_pos + n);
    const int max_pf_chunk = loop_b5.active ? std::min(cfg.max_batch_rows, loop_b5.rows_cap) : cfg.max_batch_rows;
    const bool mtp_ring_capped = shadow_kv_active || (active_kv_bank == 1);
    const int tap_chunk_cap = (mtp_tap_cap > 0)
        ? std::min(max_pf_chunk, (d_taps_g2_f32 != nullptr)
            ? (mtp_ring_capped ? max_pf_chunk : (mtp_tap_cap + mtp_g2_cap))
            : mtp_tap_cap)
        : max_pf_chunk;
    int next_tok = 0;
    std::vector<int> gr;
    static const int env_lm_rows = []() {
        const char* e = std::getenv("INKD_LAYER_MAJOR_ROWS");
        return (e && *e) ? std::atoi(e) : -1;
    }();
    static const bool env_lm_force_sub = []() {
        const char* e = std::getenv("INKD_LM_FORCE_SUB");
        return (e && *e && std::atoi(e) != 0);
    }();
    const int req_lm_rows = (env_lm_rows >= 0) ? env_lm_rows : cfg.layer_major_rows;
    int max_lm_G = 0;
    if (req_lm_rows > max_pf_chunk && num_slots == 1 && !dsa_dump.active && !shared_dump.active && !loop_probe.active && pending_img_spans.empty() && (max_pf_chunk >= 512 || env_lm_force_sub)) {
        const size_t min_tail = std::max<size_t>(
            static_cast<size_t>(4608) * H * sizeof(uint16_t) + 65536ull,
            static_cast<size_t>(512) * (2ull * H + kInter) * sizeof(half) + 2097152ull);
        const int arena_cap_rows = (shared_arena_bytes > min_tail)
            ? static_cast<int>((shared_arena_bytes - min_tail) / (static_cast<size_t>(H) * sizeof(float)))
            : 0;
        const int cap_G = std::min(req_lm_rows, std::min(8 * cfg.max_batch_rows, arena_cap_rows));
        max_lm_G = (cap_G / max_pf_chunk) * max_pf_chunk;
    }
    const int n_lm_layers = loop_b5.active ? (kNumLayers - (LoopB5State::kLEnd - LoopB5State::kLStart + 1)) : kNumLayers;
    const double ram_lm_sweep_b = static_cast<double>(expert_store.total_ram_bytes)
        * (static_cast<double>(n_lm_layers) / static_cast<double>(kNumLayers));
    // Per-token PCIe activation traffic across `n_lm_layers` (H2D blocks/p/mlpn/partial + D2H blocks/partial/mlpn/p ≈ 23*H B/layer/tok)
    const double lm_act_bytes_per_tok = static_cast<double>(n_lm_layers) * 23.0 * static_cast<double>(H);
    auto lm_worth_it = [&](int cand_G) -> bool {
        if (max_lm_G < 2 * max_pf_chunk || cand_G < 2 * max_pf_chunk) return false;
        if (env_lm_force_sub) return true;
        const int g = std::min(max_lm_G, cand_G);
        const int n_native = (g + max_pf_chunk - 1) / max_pf_chunk;
        if (n_native < 2) return false;
        const double native_b = static_cast<double>(n_native) * ram_lm_sweep_b;
        const double lm_b = ram_lm_sweep_b + static_cast<double>(g) * lm_act_bytes_per_tok;
        return (native_b > 0.0) && (lm_b <= 0.85 * native_b);
    };
    int i = 0;
    while (i < n) {
        const int rem = n - i;
        int chunk = 0;
        int super_sub = 0;
        bool want_mtp = false;
        if (!cfg.enable_mtp || skip_mtp_absorb) {
            if (lm_worth_it(rem)) {
                chunk = std::min(max_lm_G, rem);
                super_sub = max_pf_chunk;
            } else {
                chunk = std::min(max_pf_chunk, rem);
            }
            want_mtp = false;
        } else if (mtp_ring_capped && rem > std::max(tap_chunk_cap, kMtpShadowGlobalWin)) {
            const int avail = rem - kMtpShadowGlobalWin;
            if (lm_worth_it(avail)) {
                chunk = std::min(max_lm_G, avail);
                super_sub = max_pf_chunk;
            } else {
                chunk = std::min(max_pf_chunk, avail);
            }
            want_mtp = false;
        } else {
            chunk = std::min(tap_chunk_cap, rem);
            want_mtp = true;
        }
        const int rem_after = n - (i + chunk);
        const bool is_last = (rem_after == 0);
        const bool chunk_skip_logits = (!is_last && !want_mtp) || (allow_skip_l47_tail && !want_mtp && out_logits_last == nullptr);
        const int l47_guard_tail = (cfg.enable_mtp && !skip_mtp_absorb && mtp_ring_capped) ? (kMtpShadowGlobalWin + 4) : 4;
        const bool internal_skip_l47 = (!is_last && !want_mtp && chunk > MTP_BLOCK && rem_after >= l47_guard_tail);
        const bool chunk_skip_l47 = allow_skip_l47_tail
            ? (!want_mtp && out_logits_last == nullptr && chunk > MTP_BLOCK)
            : internal_skip_l47;
        int start_p = cur_pos;
        int seg_slot = 0, seg_p0 = cur_pos, seg_nr = chunk;
        forward_chunk_impl(
            suffix_tokens.data() + i, chunk, /*n_batch_segs=*/1,
            &seg_slot, &seg_p0, &seg_nr,
            /*all_logits=*/false, /*capture_taps=*/want_mtp,
            /*gpu_sample=*/false, nullptr,
            gr, nullptr, is_last ? out_logits_last : nullptr,
            /*capture_conv_hist=*/false, /*n_sample_rows=*/0, nullptr,
            /*skip_logits=*/chunk_skip_logits, /*allow_h1=*/false, nullptr,
            nullptr, nullptr, false, /*skip_l47_tail=*/chunk_skip_l47,
            /*super_sub_chunk=*/super_sub);
        if (cfg.enable_mtp) {
            if (want_mtp) {
                mtp_absorb(start_p, chunk);
            } else {
                mtp_pos = start_p + chunk;
            }
            if (cfg.suffix_draft) {
                suffix_index.push_range(suffix_tokens.data() + i, static_cast<size_t>(chunk));
            }
        }
        if (!gr.empty()) next_tok = gr[0];
        i += chunk;
    }
    return next_tok;
}

void InklingEngine::prefill_and_dump_dsa(const std::vector<int>& prompt_tokens, const std::string& doc_dir,
                                          int q_min_pos, int q_stride, int q_tail, bool dump_qin, bool dump_v) {
    int L = static_cast<int>(prompt_tokens.size());
    ensure_kv_capacity(L);
    mkdir(doc_dir.c_str(), 0755);
    // Clean previous partial files for this doc_dir
    for (int g = 0; g < 8; ++g) {
        char pbuf[512];
        for (const char* tag : {"q_prep", "rel_prep", "sink", "q_in"}) {
            snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d.bf16", doc_dir.c_str(), tag, g);
            std::remove(pbuf);
            snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d_p2.bf16", doc_dir.c_str(), tag, g);
            std::remove(pbuf);
        }
    }
    dsa_dump.active = true;
    dsa_dump.out_dir = doc_dir;
    dsa_dump.total_len = L;
    dsa_dump.q_min_pos = q_min_pos;
    dsa_dump.q_stride = std::max(1, q_stride);
    dsa_dump.q_tail = std::max(0, q_tail);
    dsa_dump.dump_qin = dump_qin;
    dsa_dump.dump_v = dump_v;
    dsa_dump.q_pos_recorded.clear();

    bool saved_mtp = cfg.enable_mtp;
    cfg.enable_mtp = false;
    auto t0 = std::chrono::steady_clock::now();
    prefill(prompt_tokens, nullptr);
    cfg.enable_mtp = saved_mtp;
    dsa_dump.active = false;

    // Dump q_pos.int32
    {
        std::string p = doc_dir + "/q_pos.int32";
        FILE* fp = fopen(p.c_str(), "wb");
        if (!fp) throw std::runtime_error("Failed to open " + p);
        fwrite(dsa_dump.q_pos_recorded.data(), sizeof(int), dsa_dump.q_pos_recorded.size(), fp);
        fclose(fp);
    }
    // Dump k_cache [8, L, 128], optional v_cache [8, L, 128], and rel_proj [16, 1024] for all 8 global layers
    std::vector<uint16_t> h_kv(static_cast<size_t>(KV_HEADS) * L * HEAD_DIM);
    std::vector<uint16_t> h_rp(static_cast<size_t>(D_REL) * REL_EXTENT);
    for (int g = 0; g < 8; ++g) {
        int l = g * 6 + 5;
        auto dump_kv = [&](const uint16_t* d_cache, const char* tag) {
            for (int h = 0; h < KV_HEADS; ++h) {
                INKD_CUDA_CHECK(cudaMemcpy(
                    h_kv.data() + static_cast<size_t>(h) * L * HEAD_DIM,
                    d_cache + static_cast<size_t>(h) * global_ring * HEAD_DIM,
                    static_cast<size_t>(L) * HEAD_DIM * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost));
            }
            char pbuf[512];
            snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d.bf16", doc_dir.c_str(), tag, g);
            FILE* fp = fopen(pbuf, "wb");
            if (!fp) throw std::runtime_error(std::string("Failed to open ") + pbuf);
            fwrite(h_kv.data(), sizeof(uint16_t), h_kv.size(), fp);
            fclose(fp);
        };
        dump_kv(d_kc[l], "k_cache");
        if (dump_v) dump_kv(d_vc[l], "v_cache");

        INKD_CUDA_CHECK(cudaMemcpy(h_rp.data(), dense[l].d_rel_proj, h_rp.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/rel_proj_g%d.bf16", doc_dir.c_str(), g);
        FILE* fp = fopen(pbuf, "wb");
        if (!fp) throw std::runtime_error(std::string("Failed to open ") + pbuf);
        fwrite(h_rp.data(), sizeof(uint16_t), h_rp.size(), fp);
        fclose(fp);
    }
    // Write meta.txt
    {
        std::string p = doc_dir + "/meta.txt";
        FILE* fp = fopen(p.c_str(), "w");
        if (!fp) throw std::runtime_error("Failed to open " + p);
        fprintf(fp, "L=%d\nNq=%zu\nq_min_pos=%d\nq_stride=%d\nq_tail=%d\ndump_qin=%d\ndump_v=%d\n",
                L, dsa_dump.q_pos_recorded.size(), q_min_pos, q_stride, q_tail, dump_qin ? 1 : 0, dump_v ? 1 : 0);
        fclose(fp);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[dsa-dump] Dumped %s: L=%d, Nq=%zu (v=%d, qin=%d) in %.2fs (%.1f tok/s)\n",
            doc_dir.c_str(), L, dsa_dump.q_pos_recorded.size(), dump_v ? 1 : 0, dump_qin ? 1 : 0, dt, L / std::max(dt, 1e-6));
}

void InklingEngine::prefill_and_dump_shared(
    const std::vector<int>& prompt_tokens, const std::string& out_dir, int stride, bool clear_files
) {
    int L = static_cast<int>(prompt_tokens.size());
    ensure_kv_capacity(L);
    mkdir(out_dir.c_str(), 0755);
    if (clear_files) {
        for (int l = 0; l < kNumLayers; ++l) {
            char pbuf[512];
            for (const char* tag : {"x", "y8", "y6u"}) {
                snprintf(pbuf, sizeof(pbuf), "%s/%s_l%02d.bf16", out_dir.c_str(), tag, l);
                std::remove(pbuf);
            }
            shared_dump.dumped_rows[l] = 0;
        }
        shared_dump.doc_idx = 0;
    }
    if (shared_dump.cap_rows < cfg.max_batch_rows) {
        if (shared_dump.d_wts_k6_unit) cudaFree(shared_dump.d_wts_k6_unit);
        if (shared_dump.d_mlp_out_k6_f32) cudaFree(shared_dump.d_mlp_out_k6_f32);
        shared_dump.cap_rows = cfg.max_batch_rows;
        INKD_CUDA_CHECK(cudaMalloc(&shared_dump.d_wts_k6_unit, static_cast<size_t>(shared_dump.cap_rows) * 8 * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&shared_dump.d_mlp_out_k6_f32, static_cast<size_t>(shared_dump.cap_rows) * H * sizeof(float)));
    }
    shared_dump.active = true;
    shared_dump.out_dir = out_dir;
    shared_dump.stride = std::max(1, stride);
    bool saved_mtp = cfg.enable_mtp;
    cfg.enable_mtp = false;
    auto t0 = std::chrono::steady_clock::now();
    prefill(prompt_tokens, nullptr);
    cfg.enable_mtp = saved_mtp;
    shared_dump.active = false;
    shared_dump.doc_idx++;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[shared-dump] doc#%d L=%d stride=%d total_L0=%llu total_L30=%llu in %.2fs (%.1f tok/s)\n",
            shared_dump.doc_idx, L, shared_dump.stride,
            static_cast<unsigned long long>(shared_dump.dumped_rows[0]),
            static_cast<unsigned long long>(shared_dump.dumped_rows[30]),
            dt, L / std::max(dt, 1e-6));
}

void InklingEngine::probe_forward_logits(
    const std::vector<int>& tokens, int n_eval, std::vector<float>& out_logits,
    std::vector<uint16_t>* out_blocks_9
) {
    reset_state();
    int rows = static_cast<int>(tokens.size());
    if (rows <= 0 || rows > cfg.max_batch_rows) throw std::runtime_error("probe_forward_logits requires rows <= max_batch_rows");
    n_eval = std::min(n_eval, rows);
    std::vector<int> gr;
    forward_chunk(tokens.data(), rows, /*all_logits=*/false, /*capture_taps=*/false, gr, nullptr, false);

    cudaStream_t st = compute_stream;
    if (out_blocks_9) {
        out_blocks_9->resize(static_cast<size_t>(9) * rows * H);
        for (int b = 0; b < 8; ++b) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                out_blocks_9->data() + static_cast<size_t>(b) * rows * H,
                d_blocks + static_cast<size_t>(b) * cfg.max_batch_rows * H,
                static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
        }
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            out_blocks_9->data() + static_cast<size_t>(8) * rows * H,
            d_p, static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
    }

    // Compute exact final AttnRes + RMSNorm + softcapped unembed logits for the last `n_eval` rows!
    int first_row = rows - n_eval;
    InkMixArgs fma{};
    for (int b = 0; b < 8; ++b) {
        fma.blocks[b] = d_blocks + (static_cast<size_t>(b) * cfg.max_batch_rows + first_row) * H;
    }
    fma.partial = d_p + static_cast<size_t>(first_row) * H;
    fma.partial_bf16 = 1;
    fma.query = d_output_query;
    fma.n_blocks = 8;
    fma.nq = 1;
    fma.norm[0] = d_final_norm;
    fma.out = d_mlp_normed;
    fma.rows = n_eval;
    fma.C = H;
    fma.eps = 1e-6f;
    ink_mix_fast<1><<<n_eval, 576, 0, st>>>(fma);

    float* d_probe_logits = nullptr;
    INKD_CUDA_CHECK(cudaMalloc(&d_probe_logits, static_cast<size_t>(n_eval) * UNPADDED_VOCAB * sizeof(float)));
    LinearWeight unembed_view = unembed;
    unembed_view.N = UNPADDED_VOCAB;
    // Call unembed in batches of <=8 rows so MXFP8/NF12 uses the fast GEMV path without dequant_tmp overflow!
    for (int i = 0; i < n_eval; i += 8) {
        int m = std::min(8, n_eval - i);
        linear_forward(unembed_view, d_mlp_normed + static_cast<size_t>(i) * H, m,
                       d_probe_logits + static_cast<size_t>(i) * UNPADDED_VOCAB, true /*f32*/, st);
    }
    launch_ink2_softcap(d_probe_logits, static_cast<long long>(n_eval) * UNPADDED_VOCAB, 30.0f, st);
    out_logits.resize(static_cast<size_t>(n_eval) * UNPADDED_VOCAB);
    INKD_CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), d_probe_logits, out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    cudaFree(d_probe_logits);
}

int InklingEngine::decode_step(int token_id, float* out_logits, uint64_t step_seed) {
    ensure_kv_capacity(cur_pos + 1);
    std::vector<int> gr;
    int start_p = cur_pos;
    int seg_slot = 0, seg_p0 = cur_pos, seg_nr = 1;
    uint8_t seg_is_dec = 1u;
    uint64_t seg_seed = step_seed;
    forward_chunk_impl(
        &token_id, 1, /*n_batch_segs=*/1,
        &seg_slot, &seg_p0, &seg_nr,
        /*all_logits=*/false, /*capture_taps=*/cfg.enable_mtp,
        /*gpu_sample=*/false, nullptr,
        gr, nullptr, out_logits, /*capture_conv_hist=*/false,
        /*n_sample_rows=*/0, nullptr, /*skip_logits=*/false,
        /*allow_h1=*/false, nullptr, nullptr, nullptr, false, false, 0,
        &seg_is_dec, &seg_seed, nullptr);
    if (cfg.enable_mtp) {
        mtp_absorb(start_p, 1);
        if (cfg.suffix_draft) suffix_index.push(token_id);
    }
    return gr[0];
}

void InklingEngine::mtp_absorb(int start_pos, int rows) {
    if (!mtp.loaded || rows <= 0) return;
    auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;
    const bool do_ev = cfg.event_profile && ev_prof_init && (rows <= MTP_BLOCK);
    if (do_ev) INKD_CUDA_CHECK(cudaEventRecord(ev_mtp_a0, st));

    if (rows <= mtp_tap_cap) {
        // Legacy path for decode & <=1024-row chunks (100% unchanged for CUDA Graphs & MTP verify!)
        for (int f = 0; f < 6; ++f) {
            const uint16_t* norm_w = (f < 5) ? mtp.layers[f].d_dflare_norm : mtp.d_markov_dflare;
            launch_dsp_mix(d_taps, mtp.d_fuse_alpha + f * 8, norm_w,
                           d_mtp_fused + static_cast<size_t>(f) * rows * H, rows, 8, H, 1e-6f, st);
        }
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            d_mtp_newest_f,
            d_mtp_fused + (static_cast<size_t>(5) * rows + (rows - 1)) * H,
            H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));

        for (int l = 0; l < MTP_LAYERS; ++l) {
            const auto& ml = mtp.layers[l];
            const bool mtp_full_global = ml.is_global && !shadow_kv_active && (active_kv_bank == 0);
            const int eff_win = ml.is_global ? kMtpShadowGlobalWin : SWA_WIN;
            const int skip = mtp_full_global ? 0 : std::max(0, rows - eff_win);
            const int n_abs = rows - skip;
            const uint16_t* fin = d_mtp_fused + (static_cast<size_t>(l) * rows + skip) * H;
            linear_forward(ml.ctx_kv_proj, fin, n_abs, d_mtp_ctx_kv, false, st);
            int ring = mtp_full_global ? (global_ring + MTP_BLOCK) : (eff_win + MTP_BLOCK);
            launch_dsp_qk(d_mtp_ctx_kv, nullptr, ml.d_k_norm_ctx, nullptr, d_mtp_kc[l], d_mtp_vc[l],
                          2 * KV_DIM, n_abs, 0, KV_HEADS, ring, start_pos + skip, 1e-6f, 1e6f, st);
        }
    } else {
        // On-the-fly fused MTP absorb for rows in (1024 .. 8192]:
        //   - d_taps holds trailing `n_tail = mtp_tap_cap` (1024) raw BF16 rows -> exact SWA (L0,1,3,4), Markov (f=5), and L2 tail!
        //   - d_taps_g2_f32 holds exact FP32 tap sum for earlier `n_g2_hi = min(rows, 4096) - 1024` rows -> 0.0 ULP L2 head!
        const int n_tail = mtp_tap_cap;
        const int keep_g2 = std::min(rows, mtp_tap_cap + mtp_g2_cap);
        const int n_g2_hi = keep_g2 - n_tail;

        // Channel 5 (Markov head): only the single final row is needed!
        launch_dsp_mix(d_taps + static_cast<size_t>(n_tail - 1) * 8 * H, mtp.d_fuse_alpha + 5 * 8,
                       mtp.d_markov_dflare, d_mtp_newest_f, 1, 8, H, 1e-6f, st);

        for (int l = 0; l < MTP_LAYERS; ++l) {
            const auto& ml = mtp.layers[l];
            if (ml.is_global) {
                const bool mtp_full_global = !shadow_kv_active && (active_kv_bank == 0);
                const int ring = mtp_full_global ? (global_ring + MTP_BLOCK) : (kMtpShadowGlobalWin + MTP_BLOCK);
                if (n_g2_hi > 0) {
                    launch_dsp_rmsnorm_f32_to_bf16(d_taps_g2_f32, ml.d_dflare_norm, d_mtp_fused, n_g2_hi, H, 1e-6f, st);
                }
                launch_dsp_mix(d_taps, mtp.d_fuse_alpha + l * 8, ml.d_dflare_norm,
                               d_mtp_fused + static_cast<size_t>(n_g2_hi) * H, n_tail, 8, H, 1e-6f, st);
                linear_forward(ml.ctx_kv_proj, d_mtp_fused, keep_g2, d_mtp_ctx_kv, false, st);
                launch_dsp_qk(d_mtp_ctx_kv, nullptr, ml.d_k_norm_ctx, nullptr, d_mtp_kc[l], d_mtp_vc[l],
                              2 * KV_DIM, keep_g2, 0, KV_HEADS, ring, start_pos + (rows - keep_g2), 1e-6f, 1e6f, st);
            } else {
                const int n_swa = std::min(n_tail, SWA_WIN);
                const int tap_off = n_tail - n_swa;
                launch_dsp_mix(d_taps + static_cast<size_t>(tap_off) * 8 * H, mtp.d_fuse_alpha + l * 8,
                               ml.d_dflare_norm, d_mtp_fused, n_swa, 8, H, 1e-6f, st);
                linear_forward(ml.ctx_kv_proj, d_mtp_fused, n_swa, d_mtp_ctx_kv, false, st);
                launch_dsp_qk(d_mtp_ctx_kv, nullptr, ml.d_k_norm_ctx, nullptr, d_mtp_kc[l], d_mtp_vc[l],
                              2 * KV_DIM, n_swa, 0, KV_HEADS, SWA_WIN + MTP_BLOCK, start_pos + (rows - n_swa), 1e-6f, 1e6f, st);
            }
        }
    }
    mtp_pos = start_pos + rows;
    if (do_ev) INKD_CUDA_CHECK(cudaEventRecord(ev_mtp_a1, st));
    if (cfg.profile) {
        cudaStreamSynchronize(st);
        prof.mtp_absorb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void InklingEngine::mtp_draft(
    int anchor_token, int depth, std::vector<int>& drafted_tokens,
    bool stochastic, float temp, float top_p, uint64_t seed
) {
    auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;
    const bool do_ev = cfg.event_profile && ev_prof_init;
    const int T = MTP_BLOCK; // 8
    depth = std::min(depth, T - 1);
    const int pos0 = mtp_pos; // anchor position
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    const int draft_v = eff_mtp_vocab_cut(); // Hot-vocab V_hot or Ch. 151 mtp_vocab_cut or full UNPADDED_VOCAB
    const bool use_stoch = stochastic && (temp > 1e-5f) && (d_mtp_draft_q != nullptr) && (draft_v == mtp_draft_q_v);

    if (do_ev) INKD_CUDA_CHECK(cudaEventRecord(ev_mtp_d0, st));
    // Pre-graph tiny async H2D staging (row-0 anchor embed via 9 KB pinned bounce + initial walk[0])
    std::memcpy(h_emb_pin, h_embed + static_cast<size_t>(anchor_token) * H, H * sizeof(uint16_t));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_embed_gather, h_emb_pin, H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    h_mtp_walk_pin[0] = anchor_token;
    for (int i = 1; i < 8; ++i) h_mtp_walk_pin[i] = 0;
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_walk, h_mtp_walk_pin, 8 * sizeof(int), cudaMemcpyHostToDevice, st));
    if (use_stoch) {
        for (int s = 0; s < depth; ++s) {
            h_mtp_draft_params_pin[s] = SlotSampleParams{temp, top_p, seed, static_cast<uint32_t>(pos0 + s), 0u};
        }
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_draft_params, h_mtp_draft_params_pin,
                                        static_cast<size_t>(depth) * sizeof(SlotSampleParams), cudaMemcpyHostToDevice, st));
    }

    auto run_markov = [&]() {
        const bool fuse_zero_state = (MTP_RANK <= 256);
        ink_launch_pdl(ink_env_pdl_enabled(), dim3((3 * MTP_RANK + 7) / 8), dim3(256), 0, st,
            ink_dsp_ctx_fast,
            (const uint16_t*)(d_mtp_x + H), (const uint16_t*)d_mtp_newest_f,
            (const uint16_t*)mtp.d_rnn_proj_w, (const uint16_t*)mtp.d_rnn_proj_b,
            d_mtp_rnn_ctx, depth, H, MTP_RANK,
            fuse_zero_state ? d_mtp_rnn_state : (uint16_t*)nullptr);
        if (!fuse_zero_state) {
            INKD_CUDA_CHECK(cudaMemsetAsync(d_mtp_rnn_state, 0, MTP_RANK * sizeof(uint16_t), st));
        }
        if (mtp.hot_vocab_size > 0) {
            linear_forward(mtp.unembed_hot, d_mtp_x + H, depth, d_mtp_base, /*out_f32=*/false, st);
        } else {
            LinearWeight unembed_view = unembed;
            unembed_view.N = draft_v;
            linear_forward(unembed_view, d_mtp_x + H, depth, d_mtp_base, /*out_f32=*/false, st);
        }
        for (int s = 0; s < depth; ++s) {
            if (MTP_RANK <= 256 && ((3 * MTP_RANK) % 16 == 0)) {
                const int n_blks = (3 * MTP_RANK) / 16;
                ink_launch_pdl(ink_env_pdl_enabled(), dim3(n_blks), dim3(256), 0, st,
                    ink_dsp_rnn_qkpv,
                    (const float*)(d_mtp_rnn_ctx + static_cast<size_t>(s) * 3 * MTP_RANK),
                    (const uint16_t*)mtp.d_rnn_proj_w, (const uint16_t*)mtp.d_markov_w1, (const int*)d_mtp_walk, s,
                    d_mtp_rnn_state, d_mtp_latent, d_mtp_po, d_mtp_qkpv_counts, MTP_RANK, H);
            } else {
                launch_dsp_rnn(d_mtp_rnn_ctx + static_cast<size_t>(s) * 3 * MTP_RANK,
                               mtp.d_rnn_proj_w, mtp.d_markov_w1, d_mtp_walk, s,
                               d_mtp_rnn_state, d_mtp_latent, MTP_RANK, H, st);
            }
            if (use_stoch) {
                float* q_dst = d_mtp_draft_q + static_cast<size_t>(s) * draft_v;
                if (mtp.d_fold_fp8) {
                    ink_dsp_vocab_fp8_logits<<<512, 256, 0, st>>>(
                        d_mtp_base + static_cast<size_t>(s) * draft_v,
                        d_mtp_latent, mtp.d_fold_fp8, mtp.d_fold_s, mtp.d_fbias,
                        draft_v, q_dst);
                } else {
                    ink_dsp_vocab_bf16_logits<<<512, 256, 0, st>>>(
                        d_mtp_base + static_cast<size_t>(s) * draft_v,
                        d_mtp_latent, mtp.d_fold, mtp.d_fbias,
                        draft_v, q_dst);
                }
                ink_dsp_draft_sample_q<<<1, 1024, 0, st>>>(
                    q_dst, draft_v, d_mtp_draft_params, s,
                    mtp.d_hot_vocab_ids, d_mtp_walk, d_mtp_draft_q_tok, d_mtp_margin);
            } else {
                if (mtp.d_fold_fp8) {
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3(512), dim3(256), 0, st,
                        ink_dsp_vocab_fp8_top1_qkpv,
                        (const uint16_t*)(d_mtp_base + static_cast<size_t>(s) * draft_v),
                        (const uint16_t*)d_mtp_latent, (const __nv_fp8_e4m3*)mtp.d_fold_fp8,
                        (const float*)mtp.d_fold_s, (const uint16_t*)mtp.d_fbias,
                        draft_v, d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id,
                        d_mtp_qkpv_counts + 1, d_mtp_walk + s + 1, d_mtp_margin + s,
                        (const int*)mtp.d_hot_vocab_ids);
                } else {
                    ink_dsp_vocab_bf16_top1_p1<<<512, 256, 0, st>>>(
                        d_mtp_base + static_cast<size_t>(s) * draft_v,
                        d_mtp_latent, mtp.d_fold, mtp.d_fbias,
                        draft_v, d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id);
                    ink_dsp_vocab_top1_p2<<<1, 512, 0, st>>>(
                        d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id, 512,
                        d_mtp_walk + s + 1, d_mtp_margin + s, mtp.d_hot_vocab_ids);
                }
            }
        }
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_mtp_walk_pin + 1, d_mtp_walk + 1, depth * sizeof(int), cudaMemcpyDeviceToHost, st));
        // Copy distribution-level sharpness to host: q_max[s] = max_v q_s(v) when use_stoch (100% independent of sampled token d_s!),
        // or top1-top2 logit margin when greedy. d_mtp_draft_q_tok remains intact on device for exact Leviathan verification!
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_mtp_margin_pin, d_mtp_margin, depth * sizeof(float), cudaMemcpyDeviceToHost, st));
    };

    if (cfg.mtp_device_chain && cfg.enable_graphs) {
        // ds41d Ch. 154: Full 5-layer MTP transformer + Markov head walk in ONE captured CUDA Graph!
        h_mtp_pos_pin[0] = pos0;
        h_mtp_pos_pin[1] = pos0 + T;
        h_mtp_pos_pin[2] = std::max(0, pos0 + T - SWA_WIN);
        h_mtp_pos_pin[3] = pos0 + T - 1;
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_mtp_pos_pin, 4 * sizeof(int), cudaMemcpyHostToDevice, st));

        const int nsp_regime = (pos0 + T <= 256) ? 0 : 1;
        const uint64_t gkey = (static_cast<uint64_t>(use_stoch ? 1 : 0) << 35) |
                              (static_cast<uint64_t>(active_kv_bank & 1) << 34) |
                              (static_cast<uint64_t>(shadow_kv_active ? 1 : 0) << 33) |
                              (static_cast<uint64_t>(mtp.hot_vocab_size > 0 ? 1 : 0) << 32) |
                              (static_cast<uint64_t>(draft_v) << 8) |
                              (static_cast<uint64_t>(depth) << 1) |
                              static_cast<uint64_t>(nsp_regime);
        auto dit = mtp_draft_graph_cache.find(gkey);
        if (dit == mtp_draft_graph_cache.end()) {
            cudaGraph_t gr = nullptr;
            INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_mtp_resid, 1, H, 1e-6f, st);
            {
                dim3 gm(((H / 8) + 255) / 256, T - 1, 1);
                ink_launch_pdl(ink_env_pdl_enabled(), gm, dim3(256), 0, st,
                    ink_broadcast_mask_embed, (const uint16_t*)mtp.d_mask_embed, d_mtp_resid, T, H);
            }
            launch_dsp_addnorm(d_mtp_resid, nullptr, 0, T * H, mtp.layers[0].d_input_norm, d_mtp_x, T, H, 1e-6f, st);
            for (int l = 0; l < MTP_LAYERS; ++l) {
                const auto& ml = mtp.layers[l];
                const bool mtp_full_global = ml.is_global && !shadow_kv_active && (active_kv_bank == 0);
                const int eff_win = ml.is_global ? kMtpShadowGlobalWin : SWA_WIN;
                const int ring = mtp_full_global ? (global_ring + MTP_BLOCK) : (eff_win + MTP_BLOCK);
                const int nsp_mtp = (nsp_regime == 0) ? 1 : (ml.is_global ? 8 : 4);
                linear_forward(ml.qkv_proj, d_mtp_x, T, d_mtp_qkv, false, st);
                launch_dsp_qk(d_mtp_qkv, ml.d_q_norm, ml.d_k_norm, d_mtp_q, d_mtp_kc[l], d_mtp_vc[l],
                              Q_DIM + 2 * KV_DIM, T, Q_HEADS, KV_HEADS, ring, /*pos0=*/0, 1e-6f, 1e6f, st, d_mtp_pos);
                ink_launch_pdl(ink_env_pdl_enabled(), dim3(nsp_mtp, KV_HEADS, 3), dim3(128), 0, st,
                    ink_dsp_attn_tc_qkpv,
                    (const uint16_t*)d_mtp_q, (const uint16_t*)d_mtp_kc[l], (const uint16_t*)d_mtp_vc[l],
                    d_mtp_po, d_mtp_pml, d_mtp_qkpv_counts, d_mtp_att,
                    T, Q_HEADS, KV_HEADS, ring, /*lo=*/0, /*hi=*/0, nsp_mtp, scale,
                    (const int*)d_mtp_pos, mtp_full_global ? 0 : eff_win);
                linear_forward(ml.o_proj, d_mtp_att, T, d_mtp_y, true /*f32*/, st);
                launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, ml.d_post_norm, d_mtp_x, T, H, 1e-6f, st);
                if (ml.gu_proj.fmt == DenseFormat::NVFP4 && T >= 2 && T <= 8 && ((ml.gu_proj.K & 127) == 0)) {
                    ink_launch_pdl(ink_env_pdl_enabled(), dim3((MTP_INTER + 7) / 8), dim3(256), 0, st,
                        ink_nvfp4_tc_m8_k128_pf_glu<0, 8, 3>,
                        d_mtp_x, ml.gu_proj.d_nvfp4_q, ml.gu_proj.d_nvfp4_s, ml.gu_proj.d_nvfp4_g,
                        d_mtp_act, T, MTP_INTER, H, 4.0f, 25.0f);
                    if (ml.down_proj.fmt == DenseFormat::NVFP4 && ((ml.down_proj.K & 127) == 0)) {
                        ink_launch_pdl(ink_env_pdl_enabled(), dim3((ml.down_proj.N + 15) / 16), dim3(256), 0, st,
                            ink_nvfp4_tc_m8_k128_pf<8, 3>,
                            (const uint16_t*)d_mtp_act, ml.down_proj.d_nvfp4_q, ml.down_proj.d_nvfp4_s, ml.down_proj.d_nvfp4_g,
                            (void*)d_mtp_y, T, ml.down_proj.N, ml.down_proj.K, 1);
                    } else {
                        linear_forward(ml.down_proj, d_mtp_act, T, d_mtp_y, true /*f32*/, st);
                    }
                } else {
                    linear_forward(ml.gu_proj, d_mtp_x, T, d_mtp_gu, false, st);
                    dim3 gsw(((MTP_INTER / 8) + 255) / 256, T, 1);
                    ink_swiglu_packed_bf16<<<gsw, 256, 0, st>>>(d_mtp_gu, d_mtp_act, T, MTP_INTER);
                    linear_forward(ml.down_proj, d_mtp_act, T, d_mtp_y, true /*f32*/, st);
                }
                const uint16_t* next_norm = (l + 1 < MTP_LAYERS) ? mtp.layers[l + 1].d_input_norm : mtp.d_norm;
                launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, next_norm, d_mtp_x, T, H, 1e-6f, st);
            }
            run_markov();
            INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            cudaGraphExec_t exec = nullptr;
            INKD_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            INKD_CUDA_CHECK(cudaGraphDestroy(gr));
            dit = mtp_draft_graph_cache.emplace(gkey, exec).first;
        }
        INKD_CUDA_CHECK(cudaGraphLaunch(dit->second, st));
    } else {
        // Eager 5-layer MTP transformer (fallback when --mtp-device-chain 0 or --graphs 0)
        launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_mtp_resid, 1, H, 1e-6f, st);
        {
            dim3 gm(((H / 8) + 255) / 256, T - 1, 1);
            ink_broadcast_mask_embed<<<gm, 256, 0, st>>>(mtp.d_mask_embed, d_mtp_resid, T, H);
        }
        launch_dsp_addnorm(d_mtp_resid, nullptr, 0, T * H, mtp.layers[0].d_input_norm, d_mtp_x, T, H, 1e-6f, st);
        for (int l = 0; l < MTP_LAYERS; ++l) {
            const auto& ml = mtp.layers[l];
            const bool mtp_full_global = ml.is_global && !shadow_kv_active && (active_kv_bank == 0);
            const int eff_win = ml.is_global ? kMtpShadowGlobalWin : SWA_WIN;
            int ring = mtp_full_global ? (global_ring + MTP_BLOCK) : (eff_win + MTP_BLOCK);
            linear_forward(ml.qkv_proj, d_mtp_x, T, d_mtp_qkv, false, st);
            launch_dsp_qk(d_mtp_qkv, ml.d_q_norm, ml.d_k_norm, d_mtp_q, d_mtp_kc[l], d_mtp_vc[l],
                          Q_DIM + 2 * KV_DIM, T, Q_HEADS, KV_HEADS, ring, pos0, 1e-6f, 1e6f, st);
            int hi = pos0 + T - 1;
            int lo = mtp_full_global ? 0 : std::max(0, hi - eff_win + 1);
            const int n_keys_mtp = hi - lo + 1;
            const int nsp_mtp = (n_keys_mtp <= 256) ? 1 : (ml.is_global ? 8 : 4);
            ink_dsp_attn_tc_qkpv<<<dim3(nsp_mtp, KV_HEADS, 3), 128, 0, st>>>(
                d_mtp_q, d_mtp_kc[l], d_mtp_vc[l], d_mtp_po, d_mtp_pml, d_mtp_qkpv_counts, d_mtp_att,
                T, Q_HEADS, KV_HEADS, ring, lo, hi, nsp_mtp, scale);
            linear_forward(ml.o_proj, d_mtp_att, T, d_mtp_y, true /*f32*/, st);
            launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, ml.d_post_norm, d_mtp_x, T, H, 1e-6f, st);
            linear_forward(ml.gu_proj, d_mtp_x, T, d_mtp_gu, false, st);
            dim3 gsw(((MTP_INTER / 8) + 255) / 256, T, 1);
            ink_swiglu_packed_bf16<<<gsw, 256, 0, st>>>(d_mtp_gu, d_mtp_act, T, MTP_INTER);
            linear_forward(ml.down_proj, d_mtp_act, T, d_mtp_y, true /*f32*/, st);
            const uint16_t* next_norm = (l + 1 < MTP_LAYERS) ? mtp.layers[l + 1].d_input_norm : mtp.d_norm;
            launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, next_norm, d_mtp_x, T, H, 1e-6f, st);
        }
        if (cfg.enable_graphs && !cfg.profile) {
            const uint64_t mkey = (static_cast<uint64_t>(use_stoch ? 1 : 0) << 35) |
                                  (static_cast<uint64_t>(active_kv_bank & 1) << 34) |
                                  (static_cast<uint64_t>(draft_v) << 8) | static_cast<uint64_t>(depth);
            auto mit = mtp_markov_graph_cache.find(mkey);
            if (mit == mtp_markov_graph_cache.end()) {
                cudaGraph_t gr = nullptr;
                INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                run_markov();
                INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                cudaGraphExec_t exec = nullptr;
                INKD_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                INKD_CUDA_CHECK(cudaGraphDestroy(gr));
                mit = mtp_markov_graph_cache.emplace(mkey, exec).first;
            }
            INKD_CUDA_CHECK(cudaGraphLaunch(mit->second, st));
        } else {
            run_markov();
        }
    }

    drafted_tokens.resize(depth);
    if (do_ev) INKD_CUDA_CHECK(cudaEventRecord(ev_mtp_d1, st));
    INKD_CUDA_CHECK(cudaEventRecord(final_done_ev, st));
    expert_store.spin_wait_event(final_done_ev, cfg.moe_spin_us);
    if (do_ev) {
        float dm = 0.0f;
        cudaEventElapsedTime(&dm, ev_mtp_d0, ev_mtp_d1);
        ev_prof.mtp_draft_ms += static_cast<double>(dm);
        float am = 0.0f;
        if (ev_prof.mtp_calls > 0 && cudaEventElapsedTime(&am, ev_mtp_a0, ev_mtp_a1) == cudaSuccess) {
            ev_prof.mtp_abs_ms += static_cast<double>(am);
        }
        ev_prof.mtp_calls++;
    }
    std::memcpy(drafted_tokens.data(), h_mtp_walk_pin + 1, depth * sizeof(int));
    if (cfg.profile) {
        prof.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void InklingEngine::backup_conv_states() {
    if (!d_conv_bak_buf) throw std::runtime_error("backup_conv_states requires cfg.enable_mtp=true during init");
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_bak_buf, d_conv_state_buf, conv_state_bytes, cudaMemcpyDeviceToDevice, compute_stream));
}

std::vector<int> InklingEngine::decode_step_mtp(int anchor_token, int depth, int eos_id, int max_emit) {
    ensure_kv_capacity(cur_pos + MTP_BLOCK);
    // 1. Wave 2 #2: Exact Longest-Suffix (4..128) + JSON/Diff Shadow-View Drafting inside CUDA-graphed M<=8!
    std::vector<int> drafted;
    bool used_copy = false;
    int match_n = 0;
    if (cfg.suffix_draft && cfg.enable_mtp && depth > 0) {
        const int rem_ctx = std::max(0, max_context_limit - cur_pos - 1);
        const int rem_emit = std::max(0, max_emit - 1);
        const int max_want = std::min({MTP_BLOCK - 1, rem_ctx, rem_emit});
        if (max_want > 0) {
            match_n = suffix_index.lookup_ex(anchor_token, max_want, drafted, nullptr);
            const int chosen_w = suffix_policy.choose_copy_width(match_n, static_cast<int>(drafted.size()), depth, false);
            if (chosen_w > 0) {
                drafted.resize(static_cast<size_t>(chosen_w));
                used_copy = true;
            } else {
                drafted.clear();
                match_n = 0;
            }
        }
    }

    int eff_depth = static_cast<int>(drafted.size());
    if (!used_copy) {
        // 1b. Draft via 5-layer MTP DSpark (T=8 transformer already computes all 7 slots; Zero-Entropy extends 4->5..7 on H<tau!)
        const int rem_ctx = std::max(0, max_context_limit - cur_pos - 1);
        const int rem_emit = std::max(0, max_emit - 1);
        const bool want_ze = (cfg.mtp_ze_tau > 0.0f) && (depth > 0) && (depth < MTP_BLOCK - 1);
        const int draft_cap = want_ze ? std::min({MTP_BLOCK - 1, rem_ctx, rem_emit}) : std::min({depth, rem_ctx, rem_emit});
        const int run_d = std::max(std::min(depth, std::min(rem_ctx, rem_emit)), draft_cap);
        mtp_draft(anchor_token, run_d, drafted);
        eff_depth = std::min(depth, static_cast<int>(drafted.size()));
        if (want_ze && static_cast<int>(drafted.size()) > eff_depth) {
            float cum = 1.0f;
            for (int s = 0; s < eff_depth; ++s) {
                cum *= 1.0f / (1.0f + std::exp(-h_mtp_margin_pin[s]));
            }
            for (int s = eff_depth; s < static_cast<int>(drafted.size()); ++s) {
                const float ps = 1.0f / (1.0f + std::exp(-h_mtp_margin_pin[s]));
                cum *= ps;
                if (ps >= cfg.mtp_ze_tau && cum >= cfg.mtp_ze_cum_min) {
                    eff_depth = s + 1;
                } else {
                    break;
                }
            }
        }
        drafted.resize(static_cast<size_t>(eff_depth));

        // Optional confidence-gated adaptive verify truncation (ds41d Change 90, 100% lossless exact parity!):
        if (cfg.mtp_stop_conf > 0.0f && eff_depth > cfg.mtp_min_depth) {
            float cum_conf = 1.0f;
            int keep = 0;
            for (int s = 0; s < eff_depth; ++s) {
                float p_est = 1.0f / (1.0f + std::exp(-h_mtp_margin_pin[s]));
                cum_conf *= p_est;
                keep = s + 1;
                if (keep >= cfg.mtp_min_depth && cum_conf < cfg.mtp_stop_conf) break;
            }
            eff_depth = keep;
            drafted.resize(eff_depth);
        }
    }

    std::vector<int> verify_in;
    verify_in.reserve(1 + eff_depth);
    verify_in.push_back(anchor_token);
    for (int t : drafted) verify_in.push_back(t);

    // 2. Backup conv states & verify all `1 + eff_depth` tokens in ONE parallel forward pass (with optional H1 cutoff)!
    backup_conv_states();
    int start_pos = cur_pos;
    std::vector<int> target_greedy;
    forward_chunk(
        verify_in.data(), static_cast<int>(verify_in.size()),
        /*all_logits=*/true, /*capture_taps=*/true, target_greedy, nullptr,
        /*capture_conv_hist=*/true, /*allow_h1=*/true, nullptr);

    // 3. Exact lossless greedy verification (handles BOTH uncut and H1 mid-forward truncated `r_kept` rows!):
    //    Stop immediately on eos_id or max_emit so cur_pos & conv rewind sit right before eos_id!
    const int r_kept = static_cast<int>(target_greedy.size());
    const bool h1_cut = (r_kept < static_cast<int>(verify_in.size()));
    const int n_verify_drafts = h1_cut ? std::min(r_kept, eff_depth) : eff_depth;

    std::vector<int> accepted;
    int n_verified_rows = 1; // row 0 (anchor_token) is ALWAYS committed!
    int accepted_drafts = 0;
    bool rejected = false;
    for (int i = 0; i < n_verify_drafts; ++i) {
        accepted.push_back(target_greedy[i]);
        if ((eos_id >= 0 && target_greedy[i] == eos_id) || static_cast<int>(accepted.size()) >= max_emit) {
            if (target_greedy[i] == drafted[i]) accepted_drafts++;
            else rejected = true;
            break;
        }
        if (target_greedy[i] == drafted[i]) {
            accepted_drafts++;
            if (n_verified_rows < r_kept) {
                n_verified_rows++;
            }
        } else {
            rejected = true;
            break;
        }
    }
    if (!h1_cut &&
        !rejected &&
        static_cast<int>(accepted.size()) < max_emit &&
        (accepted.empty() || eos_id < 0 || accepted.back() != eos_id) &&
        accepted_drafts == eff_depth &&
        n_verified_rows == 1 + eff_depth) {
        // Bonus token from final verified draft (ONLY when NOT truncated by H1)!
        accepted.push_back(target_greedy[eff_depth]);
    }

    // Update suffix drafting policy & speculative stats
    const size_t tested = static_cast<size_t>(accepted_drafts) + (rejected ? 1u : 0u);
    if (used_copy) {
        spec_stats.copy_steps++;
        spec_stats.copy_drafted += static_cast<uint64_t>(eff_depth);
        spec_stats.copy_accepted += static_cast<uint64_t>(accepted_drafts);
        suffix_policy.observe_copy(match_n, static_cast<size_t>(accepted_drafts), tested);
    } else {
        spec_stats.mtp_steps++;
        spec_stats.mtp_drafted += static_cast<uint64_t>(eff_depth);
        spec_stats.mtp_accepted += static_cast<uint64_t>(accepted_drafts);
        if (eff_depth > 0) suffix_policy.observe_drafter(static_cast<size_t>(accepted_drafts));
    }

    // 4. Absorb ONLY the `n_verified_rows` accepted rows' taps into MTP KV cache & update suffix index!
    mtp_absorb(start_pos, n_verified_rows);
    if (cfg.suffix_draft) {
        suffix_index.push_range(verify_in.data(), static_cast<size_t>(n_verified_rows));
    }

    // 5. If partial acceptance or H1 cutoff (`n_verified_rows < verify_in.size()`), rewind ALL 192 conv states in 5 us!
    if (n_verified_rows < static_cast<int>(verify_in.size())) {
        launch_ink2_conv_rewind(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites),
            reinterpret_cast<const char*>(d_conv_bak_buf),
            reinterpret_cast<const char*>(d_conv_hist_buf),
            kNumLayers * 4, H, 0, 0, n_verified_rows, compute_stream);
        cur_pos = start_pos + n_verified_rows;
        slot_pos[0] = cur_pos;
    }
    return accepted;
}

namespace {
inline OneHotVerifyResult verify_onehot_from_gpu_rows(
    const MtpVerifyRowOut* gpu_rows,
    int n_kept_rows,
    const std::vector<int>& drafts,
    std::mt19937_64& rng,
    int eos_id,
    int max_emit
) {
    OneHotVerifyResult res;
    if (n_kept_rows <= 0 || max_emit <= 0) {
        res.committed_rows = 0;
        return res;
    }
    const int n_drafts = static_cast<int>(drafts.size());
    const bool h1_cut = (n_kept_rows < n_drafts + 1);
    const int n_verify = std::min(n_drafts, n_kept_rows);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    res.committed_rows = 1;
    for (int i = 0; i < n_verify; ++i) {
        const int d = drafts[static_cast<size_t>(i)];
        const double pd = static_cast<double>(gpu_rows[i].p_draft);
        const double u = uni(rng);
        res.tested_drafts++;
        if (u < pd) {
            res.emitted.push_back(d);
            res.emitted_lps.push_back(gpu_rows[i].lp_draft);
            res.emitted_rows.push_back(i);
            res.accepted_drafts++;
            if ((eos_id >= 0 && d == eos_id) || static_cast<int>(res.emitted.size()) >= max_emit) {
                break;
            }
            if (res.committed_rows < n_kept_rows) res.committed_rows++;
        } else {
            res.emitted.push_back(gpu_rows[i].residual_id);
            res.emitted_lps.push_back(gpu_rows[i].lp_residual);
            res.emitted_rows.push_back(i);
            res.rejected = true;
            break;
        }
    }

    if (!h1_cut &&
        !res.rejected &&
        res.accepted_drafts == n_drafts &&
        n_kept_rows == n_drafts + 1 &&
        static_cast<int>(res.emitted.size()) < max_emit &&
        (res.emitted.empty() || eos_id < 0 || res.emitted.back() != eos_id)) {
        res.emitted.push_back(gpu_rows[n_drafts].full_id);
        res.emitted_lps.push_back(gpu_rows[n_drafts].lp_full);
        res.emitted_rows.push_back(n_drafts);
    }
    return res;
}
}  // namespace

std::vector<int> InklingEngine::decode_step_suffix_sampled(
    int anchor_token, int max_drafts, float temp, float top_p,
    std::mt19937_64& rng, int eos_id, int max_emit
) {
    if (!cfg.suffix_draft || !cfg.enable_mtp || max_drafts <= 0) return {};
    ensure_kv_capacity(cur_pos + 1 + std::min(max_drafts, 6));
    std::vector<int> copy_drafts;
    const int want = std::min(max_drafts, 6);
    const int match_n = suffix_index.lookup(anchor_token, want, copy_drafts);
    if (match_n <= 0 || copy_drafts.empty() || !suffix_policy.should_copy(match_n, static_cast<int>(copy_drafts.size()))) {
        return {};
    }

    const int eff_depth = static_cast<int>(copy_drafts.size());
    std::vector<int> verify_in;
    verify_in.reserve(1 + eff_depth);
    verify_in.push_back(anchor_token);
    for (int t : copy_drafts) verify_in.push_back(t);

    backup_conv_states();
    const int start_pos = cur_pos;
    const int n_in = static_cast<int>(verify_in.size());
    SlotSampleParams sp[MTP_BLOCK]{};
    int draft_ids[MTP_BLOCK]{};
    const uint64_t step_seed = rng();
    for (int i = 0; i < n_in; ++i) {
        sp[i] = SlotSampleParams{temp, top_p, step_seed, static_cast<uint32_t>(start_pos + i), 0u};
        draft_ids[i] = (i < eff_depth) ? copy_drafts[static_cast<size_t>(i)] : -1;
    }
    MtpVerifyRowOut gpu_rows[MTP_BLOCK]{};
    std::vector<int> target_greedy;
    int seg_slot = 0;
    int seg_p0 = start_pos;
    int seg_nr = n_in;
    uint8_t seg_is_dec = 1u;
    uint64_t seg_seed = step_seed;
    forward_chunk_impl(
        verify_in.data(), n_in, /*n_batch_segs=*/1,
        &seg_slot, &seg_p0, &seg_nr,
        /*all_logits=*/true, /*capture_taps=*/true, /*gpu_sample=*/false, sp,
        target_greedy, nullptr, nullptr, /*capture_conv_hist=*/true,
        /*n_sample_rows=*/0, /*sample_row_indices=*/nullptr, /*skip_logits=*/false,
        /*allow_h1=*/true, /*out_logits_all=*/nullptr, draft_ids, gpu_rows, /*mtp_verify_use_q=*/false,
        /*skip_l47_tail=*/false, /*super_sub_chunk=*/0, &seg_is_dec, &seg_seed, nullptr);

    const int r_kept = static_cast<int>(target_greedy.size());
    OneHotVerifyResult vr = verify_onehot_from_gpu_rows(gpu_rows, r_kept, copy_drafts, rng, eos_id, max_emit);

    last_step_logprobs = vr.emitted_lps;
    last_step_p_loops.clear();
    last_step_loop_actions.clear();
    if (loop_b5.active) {
        last_step_p_loops.reserve(vr.emitted_rows.size());
        last_step_loop_actions.reserve(vr.emitted_rows.size());
        for (int row_idx : vr.emitted_rows) {
            last_step_p_loops.push_back(loop_b5.h_p_loop_pin[row_idx]);
            last_step_loop_actions.push_back(loop_b5.h_action_pin[row_idx] != 0u ? 1u : 0u);
        }
        if (!last_step_p_loops.empty()) {
            slot_last_p_loop[0] = last_step_p_loops.back();
            slot_last_loop_action[0] = last_step_loop_actions.back();
        }
    }

    spec_stats.copy_steps++;
    spec_stats.copy_drafted += static_cast<uint64_t>(eff_depth);
    spec_stats.copy_accepted += static_cast<uint64_t>(vr.accepted_drafts);
    suffix_policy.observe_copy(match_n, static_cast<size_t>(vr.accepted_drafts), static_cast<size_t>(vr.tested_drafts));

    const int n_verified_rows = vr.committed_rows;
    mtp_absorb(start_pos, n_verified_rows);
    suffix_index.push_range(verify_in.data(), static_cast<size_t>(n_verified_rows));

    if (n_verified_rows < n_in) {
        launch_ink2_conv_rewind(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites),
            reinterpret_cast<const char*>(d_conv_bak_buf),
            reinterpret_cast<const char*>(d_conv_hist_buf),
            kNumLayers * 4, H, 0, 0, n_verified_rows, compute_stream);
        cur_pos = start_pos + n_verified_rows;
        slot_pos[0] = cur_pos;
    }
    return vr.emitted;
}

std::vector<int> InklingEngine::decode_step_mtp_sampled(
    int anchor_token, int depth, float temp, float top_p,
    std::mt19937_64& rng, int eos_id, int max_emit
) {
    ensure_kv_capacity(cur_pos + MTP_BLOCK);
    // 1. Wave 2 #2: Exact Longest-Suffix (4..128) + JSON/Diff Shadow-View Drafting inside CUDA-graphed M<=8!
    std::vector<int> drafted;
    bool used_copy = false;
    int match_n = 0;
    if (cfg.suffix_draft && cfg.enable_mtp && depth > 0) {
        const int rem_ctx = std::max(0, max_context_limit - cur_pos - 1);
        const int rem_emit = std::max(0, max_emit - 1);
        const int max_want = std::min({MTP_BLOCK - 1, rem_ctx, rem_emit});
        if (max_want > 0) {
            match_n = suffix_index.lookup_ex(anchor_token, max_want, drafted, nullptr);
            const int chosen_w = suffix_policy.choose_copy_width(match_n, static_cast<int>(drafted.size()), depth, false);
            if (chosen_w > 0) {
                drafted.resize(static_cast<size_t>(chosen_w));
                used_copy = true;
            } else {
                drafted.clear();
                match_n = 0;
            }
        }
    }

    int eff_depth = static_cast<int>(drafted.size());
    const float draft_temp = temp * std::max(0.0f, cfg.mtp_draft_temp_scale);
    const bool use_q_draft = (!used_copy) && (temp > 1e-5f) && (draft_temp > 1e-5f) && (d_mtp_draft_q != nullptr) && (eff_mtp_vocab_cut() == mtp_draft_q_v);
    if (!used_copy) {
        const int rem_ctx = std::max(0, max_context_limit - cur_pos - 1);
        const int rem_emit = std::max(0, max_emit - 1);
        const bool want_ze = (cfg.mtp_ze_tau > 0.0f) && (depth > 0) && (depth < MTP_BLOCK - 1);
        const int draft_cap = want_ze ? std::min({MTP_BLOCK - 1, rem_ctx, rem_emit}) : std::min({depth, rem_ctx, rem_emit});
        const int run_d = std::max(std::min(depth, std::min(rem_ctx, rem_emit)), draft_cap);
        mtp_draft(anchor_token, run_d, drafted, use_q_draft, draft_temp, top_p, rng());
        eff_depth = std::min(depth, static_cast<int>(drafted.size()));
        if (want_ze && static_cast<int>(drafted.size()) > eff_depth) {
            auto step_sharpness = [&](int s) -> float {
                return use_q_draft
                    ? std::max(0.0f, std::min(1.0f, h_mtp_margin_pin[s]))
                    : (1.0f / (1.0f + std::exp(-h_mtp_margin_pin[s])));
            };
            float cum = 1.0f;
            for (int s = 0; s < eff_depth; ++s) cum *= step_sharpness(s);
            for (int s = eff_depth; s < static_cast<int>(drafted.size()); ++s) {
                const float ps = step_sharpness(s);
                cum *= ps;
                if (ps >= cfg.mtp_ze_tau && cum >= cfg.mtp_ze_cum_min) {
                    eff_depth = s + 1;
                } else {
                    break;
                }
            }
        }
        drafted.resize(static_cast<size_t>(eff_depth));
        if (cfg.mtp_stop_conf > 0.0f && eff_depth > cfg.mtp_min_depth) {
            float cum_conf = 1.0f;
            int keep = 0;
            for (int s = 0; s < eff_depth; ++s) {
                const float p_est = use_q_draft
                    ? std::max(0.0f, std::min(1.0f, h_mtp_margin_pin[s]))
                    : (1.0f / (1.0f + std::exp(-h_mtp_margin_pin[s])));
                cum_conf *= p_est;
                keep = s + 1;
                if (keep >= cfg.mtp_min_depth && cum_conf < cfg.mtp_stop_conf) break;
            }
            eff_depth = keep;
            drafted.resize(eff_depth);
        }
    }

    std::vector<int> verify_in;
    verify_in.reserve(1 + eff_depth);
    verify_in.push_back(anchor_token);
    for (int t : drafted) verify_in.push_back(t);

    // 2. Parallel target verification + 100% GPU exact lossless speculative sampling (~130 us, 128 B D2H, CUDA-Graphed!)
    backup_conv_states();
    const int start_pos = cur_pos;
    const int n_in = static_cast<int>(verify_in.size());
    SlotSampleParams sp[MTP_BLOCK]{};
    int draft_ids[MTP_BLOCK]{};
    const uint64_t step_seed = rng();
    for (int i = 0; i < n_in; ++i) {
        sp[i] = SlotSampleParams{temp, top_p, step_seed, static_cast<uint32_t>(start_pos + i), 0u};
        draft_ids[i] = (i < eff_depth) ? drafted[static_cast<size_t>(i)] : -1;
    }
    MtpVerifyRowOut gpu_rows[MTP_BLOCK]{};
    std::vector<int> target_greedy;
    int seg_slot = 0;
    int seg_p0 = start_pos;
    int seg_nr = n_in;
    uint8_t seg_is_dec = 1u;
    uint64_t seg_seed = step_seed;
    forward_chunk_impl(
        verify_in.data(), n_in, /*n_batch_segs=*/1,
        &seg_slot, &seg_p0, &seg_nr,
        /*all_logits=*/true, /*capture_taps=*/true, /*gpu_sample=*/false, sp,
        target_greedy, nullptr, nullptr, /*capture_conv_hist=*/true,
        /*n_sample_rows=*/0, /*sample_row_indices=*/nullptr, /*skip_logits=*/false,
        /*allow_h1=*/true, /*out_logits_all=*/nullptr, draft_ids, gpu_rows, use_q_draft,
        /*skip_l47_tail=*/false, /*super_sub_chunk=*/0, &seg_is_dec, &seg_seed, nullptr);

    // 3. Exact lossless speculative verification at requested (temp, top_p)
    const int r_kept = static_cast<int>(target_greedy.size());
    OneHotVerifyResult vr = verify_onehot_from_gpu_rows(gpu_rows, r_kept, drafted, rng, eos_id, max_emit);

    last_step_logprobs = vr.emitted_lps;
    last_step_p_loops.clear();
    last_step_loop_actions.clear();
    if (loop_b5.active) {
        last_step_p_loops.reserve(vr.emitted_rows.size());
        last_step_loop_actions.reserve(vr.emitted_rows.size());
        for (int row_idx : vr.emitted_rows) {
            last_step_p_loops.push_back(loop_b5.h_p_loop_pin[row_idx]);
            last_step_loop_actions.push_back(loop_b5.h_action_pin[row_idx] != 0u ? 1u : 0u);
        }
        if (!last_step_p_loops.empty()) {
            slot_last_p_loop[0] = last_step_p_loops.back();
            slot_last_loop_action[0] = last_step_loop_actions.back();
        }
    }

    if (used_copy) {
        spec_stats.copy_steps++;
        spec_stats.copy_drafted += static_cast<uint64_t>(eff_depth);
        spec_stats.copy_accepted += static_cast<uint64_t>(vr.accepted_drafts);
        suffix_policy.observe_copy(match_n, static_cast<size_t>(vr.accepted_drafts), static_cast<size_t>(vr.tested_drafts));
    } else {
        spec_stats.mtp_steps++;
        spec_stats.mtp_drafted += static_cast<uint64_t>(eff_depth);
        spec_stats.mtp_accepted += static_cast<uint64_t>(vr.accepted_drafts);
        if (eff_depth > 0) suffix_policy.observe_drafter(static_cast<size_t>(vr.accepted_drafts));
    }

    // 4. Absorb ONLY verified rows into MTP KV cache + suffix index, rewind conv states if partial
    const int n_verified_rows = vr.committed_rows;
    mtp_absorb(start_pos, n_verified_rows);
    if (cfg.suffix_draft) {
        suffix_index.push_range(verify_in.data(), static_cast<size_t>(n_verified_rows));
    }
    if (n_verified_rows < n_in) {
        launch_ink2_conv_rewind(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites),
            reinterpret_cast<const char*>(d_conv_bak_buf),
            reinterpret_cast<const char*>(d_conv_hist_buf),
            kNumLayers * 4, H, 0, 0, n_verified_rows, compute_stream);
        cur_pos = start_pos + n_verified_rows;
        slot_pos[0] = cur_pos;
    }
    return vr.emitted;
}

size_t InklingEngine::evict_vram_for_external(size_t target_free_bytes, size_t* out_free_vram) {
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t freed = 0;
    if (free_b < target_free_bytes) {
        // Keep compiled CUDA graphs resident: layer/final/mtp graphs never capture expert pointers,
        // so avoiding clear_graph_caches() prevents ~1.5s graph-recapture stalls & VRAM fragmentation on every turn!
        freed = expert_store.evict_vram_bytes(target_free_bytes - free_b);
        INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    }
    if (out_free_vram) *out_free_vram = free_b;
    return freed;
}

size_t InklingEngine::reclaim_vram_from_external(size_t* out_free_vram) {
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    const size_t reclaimed = expert_store.reclaim_vram_bytes(~static_cast<size_t>(0));
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (out_free_vram) *out_free_vram = free_b;
    return reclaimed;
}

size_t InklingEngine::evict_vram_chunks(size_t needed_bytes, size_t* out_free_vram) {
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    const size_t freed = expert_store.evict_vram_chunks(needed_bytes);
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (out_free_vram) *out_free_vram = free_b;
    return freed;
}

size_t InklingEngine::promote_vram_chunks(size_t budget_bytes, size_t* out_free_vram) {
    INKD_CUDA_CHECK(cudaDeviceSynchronize());
    const size_t eff_budget = (budget_bytes == 0) ? ~static_cast<size_t>(0) : budget_bytes;
    const size_t promoted = expert_store.promote_vram_chunks(eff_budget);
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (out_free_vram) *out_free_vram = free_b;
    return promoted;
}

namespace {
struct KvDiskHeader {
    char     magic[8];          // "INKDKV01"
    uint32_t version;           // 1
    uint32_t flags;             // bit0=dsa, bit1=mtp, bit2=has_ckpt
    uint64_t fingerprint;
    int32_t  pos;               // Bank-0 live token count P
    int32_t  mtp_pos;
    int32_t  num_slabs;
    int32_t  n_swa_saved;
    uint64_t slab_bytes;
    uint64_t conv_slot_bytes;
    int32_t  dsa_prefix_blks_done[8];
    uint32_t num_img_spans;
    uint32_t reserved0;
    // Optional embedded latest PromptCheckpoint (P_ckpt < P, e.g. pre-<think> prompt end!)
    int32_t  ckpt_pos;
    int32_t  ckpt_mtp_pos;
    int32_t  ckpt_dsa_blks[8];
    uint32_t ckpt_num_img_spans;
    uint32_t reserved1;
};

static inline bool fd_write_all(int fd, const void* buf, size_t nbytes, off_t& off, off_t& last_advise) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    size_t rem = nbytes;
    while (rem > 0) {
        const size_t chunk = std::min(rem, size_t(64ull << 20));
        ssize_t w = ::write(fd, p, chunk);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(w);
        rem -= static_cast<size_t>(w);
        off += static_cast<off_t>(w);
    }
#ifdef __linux__
    if (off - last_advise >= static_cast<off_t>(128ull << 20)) {
        ::fdatasync(fd);
        ::posix_fadvise(fd, last_advise, off - last_advise, POSIX_FADV_DONTNEED);
        last_advise = off;
    }
#endif
    return true;
}

static inline bool fd_read_all(int fd, void* buf, size_t nbytes, off_t& off, off_t& last_advise) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    size_t rem = nbytes;
    while (rem > 0) {
        const size_t chunk = std::min(rem, size_t(64ull << 20));
        ssize_t r = ::read(fd, p, chunk);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(r);
        rem -= static_cast<size_t>(r);
        off += static_cast<off_t>(r);
    }
#ifdef __linux__
    if (off - last_advise >= static_cast<off_t>(128ull << 20)) {
        ::posix_fadvise(fd, last_advise, off - last_advise, POSIX_FADV_DONTNEED);
        last_advise = off;
    }
#endif
    return true;
}

static inline void fnv_mix_bytes(uint64_t& h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
}
static inline void fnv_mix_str(uint64_t& h, const std::string& s) {
    fnv_mix_bytes(h, s.data(), s.size());
    uint8_t sep = 0xFF;
    fnv_mix_bytes(h, &sep, 1);
}
static inline void fnv_mix_u64(uint64_t& h, uint64_t v) {
    fnv_mix_bytes(h, &v, sizeof(v));
}
}  // namespace

uint64_t InklingEngine::model_disk_fingerprint() const {
    uint64_t h = 14695981039346656037ull;
    fnv_mix_str(h, cfg.model_dir);
    if (!cfg.model_dir.empty()) {
        struct stat st{};
        const std::string cfg_json = cfg.model_dir + "/config.json";
        if (::stat(cfg_json.c_str(), &st) == 0) {
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_size));
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_mtime));
        }
    }
    const uint64_t tot_exp = static_cast<uint64_t>(
        expert_store.total_vram_experts + expert_store.total_ram_experts + expert_store.total_nvme_experts);
    const uint64_t tot_exp_bytes = static_cast<uint64_t>(
        expert_store.total_vram_bytes + expert_store.total_ram_bytes + expert_store.total_nvme_bytes);
    fnv_mix_u64(h, tot_exp);
    fnv_mix_u64(h, tot_exp_bytes);
    fnv_mix_str(h, cfg.dsa_weights_path);
    if (!cfg.dsa_weights_path.empty()) {
        struct stat st{};
        if (::stat(cfg.dsa_weights_path.c_str(), &st) == 0) {
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_size));
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_mtime));
        }
    }
    fnv_mix_str(h, cfg.shared_experts_path);
    if (!cfg.shared_experts_path.empty()) {
        struct stat st{};
        if (::stat(cfg.shared_experts_path.c_str(), &st) == 0) {
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_size));
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_mtime));
        }
    }
    fnv_mix_u64(h, static_cast<uint64_t>(shared_experts.active ? shared_experts.k_eff : 8));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.dense_fmt));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.kv_fp8 ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(kDsaR));
    fnv_mix_u64(h, static_cast<uint64_t>(kDsaPrefixBlk));
    return h;
}

uint64_t InklingEngine::adapter_disk_fingerprint() const {
    uint64_t h = 14695981039346656037ull;
    fnv_mix_str(h, cfg.adapter_path);
    if (!cfg.adapter_path.empty()) {
        struct stat st{};
        if (::stat(cfg.adapter_path.c_str(), &st) == 0) {
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_size));
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_mtime));
        }
    }
    fnv_mix_u64(h, static_cast<uint64_t>(lora.active ? lora.rank : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(loop_b5.active ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.loop_b5_prefill_t2 ? 1 : 0));
    return h;
}

uint64_t InklingEngine::kv_disk_fingerprint() const {
    uint64_t h = 14695981039346656037ull;
    fnv_mix_str(h, cfg.model_dir);
    fnv_mix_str(h, cfg.adapter_path);
    if (!cfg.adapter_path.empty()) {
        struct stat st{};
        if (::stat(cfg.adapter_path.c_str(), &st) == 0) {
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_size));
            fnv_mix_u64(h, static_cast<uint64_t>(st.st_mtime));
        }
    }
    fnv_mix_str(h, cfg.dsa_weights_path);
    fnv_mix_str(h, cfg.shared_experts_path);
    fnv_mix_u64(h, static_cast<uint64_t>(shared_experts.active ? shared_experts.k_eff : 8));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.dense_fmt));
    fnv_mix_u64(h, static_cast<uint64_t>(loop_b5.active ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.loop_b5_prefill_t2 ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.kv_fp8 ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.shadow_kv ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(cfg.enable_mtp ? 1 : 0));
    fnv_mix_u64(h, static_cast<uint64_t>(kDsaR));
    fnv_mix_u64(h, static_cast<uint64_t>(kDsaPrefixBlk));
    return h;
}

bool InklingEngine::save_bank0_kv_cache(
    const std::string& path,
    const std::vector<int>& tokens,
    const std::vector<ImageSpanMeta>& img_spans,
    size_t* out_bytes,
    double* out_ms
) {
    if (path.empty() || num_slots != 1) return false;
    auto t0 = std::chrono::steady_clock::now();

    const int prev_bank = active_kv_bank;
    struct BankGuard {
        InklingEngine* e;
        int prev;
        ~BankGuard() {
            if (e && e->active_kv_bank != prev) e->switch_kv_bank(prev);
        }
    } guard{this, prev_bank};
    if (active_kv_bank != 0) switch_kv_bank(0);

    const int P = slot_pos[0];
    if (!shadow_kv_active || !shadow_kv.initialized || P <= 0 || static_cast<int>(tokens.size()) != P) {
        return false;
    }
    if (cfg.enable_mtp && mtp_pos != P) {
        return false;
    }

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    // 1) Make ShadowKV host slabs 100% authoritative for [0 .. P-1]
    shadow_kv.flush_all_dirty_to_host(st, d2h_stream);
    const int last_page = (P - 1) >> kShadowPageShift;
    const int num_slabs = (last_page >> kShadowSlabPageShift) + 1;
    for (int g = 0; g < 8; ++g) {
        if (static_cast<int>(shadow_kv.host_slabs_h[g].size()) < num_slabs) {
            fprintf(stderr, "[inkd-kv-disk] Save aborted: layer %d has %zu slabs < %d\n",
                    g, shadow_kv.host_slabs_h[g].size(), num_slabs);
            return false;
        }
    }

    // Check if we also have a distinct prompt-end checkpoint (pos < P) so stripped-<think> turns hit [ckpt]!
    // Prefer the latest PINNED user-turn-boundary checkpoint over intermediate tool-call checkpoints so
    // the first user message after a server restart hits [ckpt] in ~4 ms instead of re-prefilling from 0!
    int best_pinned = -1;
    int best_any = -1;
    for (int i = 0; i < kPromptCkptCap; ++i) {
        if (prompt_ckpts[i].valid && prompt_ckpts[i].pos > 0 && prompt_ckpts[i].pos < P &&
            static_cast<int>(prompt_ckpts[i].tokens.size()) == prompt_ckpts[i].pos &&
            std::equal(prompt_ckpts[i].tokens.begin(), prompt_ckpts[i].tokens.end(), tokens.begin())) {
            if (prompt_ckpts[i].pinned) {
                if (best_pinned < 0 || prompt_ckpts[i].pos > prompt_ckpts[best_pinned].pos) {
                    best_pinned = i;
                }
            }
            if (best_any < 0 || prompt_ckpts[i].pos > prompt_ckpts[best_any].pos) {
                best_any = i;
            }
        }
    }
    const int best_ckpt = (best_pinned >= 0) ? best_pinned : best_any;

    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = P - lo_swa;
    KvDiskHeader hdr{};
    std::memcpy(hdr.magic, "INKDKV01", 8);
    hdr.version = 1;
    hdr.flags = (dsa_enabled ? 1u : 0u) | (cfg.enable_mtp ? 2u : 0u) | ((best_ckpt >= 0) ? 4u : 0u);
    hdr.fingerprint = kv_disk_fingerprint();
    hdr.pos = P;
    hdr.mtp_pos = mtp_pos;
    hdr.num_slabs = num_slabs;
    hdr.n_swa_saved = n_swa;
    hdr.slab_bytes = ShadowKvManager::slab_bytes_per_layer();
    hdr.conv_slot_bytes = conv_slot_bytes;
    for (int g = 0; g < 8; ++g) hdr.dsa_prefix_blks_done[g] = slot_dsa_blks_done[0][g];
    hdr.num_img_spans = static_cast<uint32_t>(img_spans.size());
    if (best_ckpt >= 0) {
        hdr.ckpt_pos = prompt_ckpts[best_ckpt].pos;
        hdr.ckpt_mtp_pos = prompt_ckpts[best_ckpt].mtp_pos;
        for (int g = 0; g < 8; ++g) hdr.ckpt_dsa_blks[g] = prompt_ckpts[best_ckpt].dsa_prefix_blks_done[g];
        hdr.ckpt_num_img_spans = static_cast<uint32_t>(prompt_ckpts[best_ckpt].img_spans.size());
    }

    const std::string tmp_path = path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[inkd-kv-disk] Failed to open %s for writing\n", tmp_path.c_str());
        return false;
    }

    off_t off = 0, last_advise = 0;
    auto write_fail = [&]() -> bool {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    };

    if (!fd_write_all(fd, &hdr, sizeof(hdr), off, last_advise)) return write_fail();
    if (!fd_write_all(fd, tokens.data(), static_cast<size_t>(P) * sizeof(int), off, last_advise)) return write_fail();
    if (!img_spans.empty()) {
        if (!fd_write_all(fd, img_spans.data(), img_spans.size() * sizeof(ImageSpanMeta), off, last_advise)) return write_fail();
    }

    // 2) Stream ShadowKV host slabs directly to NVMe (0 extra host RAM!)
    const size_t sb = ShadowKvManager::slab_bytes_per_layer();
    for (int g = 0; g < 8; ++g) {
        for (int s = 0; s < num_slabs; ++s) {
            if (!fd_write_all(fd, shadow_kv.host_slabs_h[g][s], sb, off, last_advise)) return write_fail();
        }
    }

    // Reusable host bounce buffer for D2H copies (DSA + SWA + sconv + MTP)
    std::vector<uint8_t> bounce;
    auto ensure_bounce = [&](size_t nb) {
        if (bounce.size() < nb) bounce.resize(nb);
    };

    // 3) DSA Indexer VRAM arrays [0 .. P-1]
    if (dsa_enabled) {
        const size_t ik_w = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t ik_dp = static_cast<size_t>(global_ring) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t is_w = static_cast<size_t>(P) * sizeof(half);
        const size_t is_dp = static_cast<size_t>(global_ring) * sizeof(half);
        for (int g = 0; g < 8; ++g) {
            ensure_bounce(static_cast<size_t>(KV_HEADS) * ik_w);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                bounce.data(), ik_w, d_dsa_idx_k[g], ik_dp, ik_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ik_w, off, last_advise)) return write_fail();

            ensure_bounce(static_cast<size_t>(KV_HEADS) * is_w);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                bounce.data(), is_w, d_dsa_idx_ks[g], is_dp, is_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * is_w, off, last_advise)) return write_fail();

            const int n_blks = slot_dsa_blks_done[0][g];
            if (n_blks > 0) {
                const size_t ps_w = static_cast<size_t>(n_blks + 1) * HEAD_DIM * sizeof(float);
                const size_t ps_dp = static_cast<size_t>(dsa_max_blks) * HEAD_DIM * sizeof(float);
                ensure_bounce(static_cast<size_t>(KV_HEADS) * ps_w);
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    bounce.data(), ps_w, d_dsa_ksum[g], ps_dp, ps_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) return write_fail();

                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    bounce.data(), ps_w, d_dsa_vsum[g], ps_dp, ps_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) return write_fail();
            }
        }
    }

    // 4) 40 SWA layers trailing min(P, SWA_WIN) tokens
    const size_t swa_hp = static_cast<size_t>(n_swa) * HEAD_DIM * sizeof(uint16_t);
    const size_t swa_layer_b = static_cast<size_t>(KV_HEADS) * swa_hp;
    ensure_bounce(swa_layer_b);
    for (int l = 0; l < kNumLayers; ++l) {
        if (dense[l].is_global) continue;
        const int ring_l = layer_swa_ring[l];
        const int r_lo = lo_swa % ring_l;
        const int n1 = std::min(n_swa, ring_l - r_lo);
        const int n2 = n_swa - n1;
        const size_t dp = static_cast<size_t>(ring_l) * HEAD_DIM * sizeof(uint16_t);
        const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
        const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
        for (int kv = 0; kv < 2; ++kv) {
            const uint16_t* src = (kv == 0) ? d_kc[l] : d_vc[l];
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                bounce.data(), swa_hp, src + static_cast<size_t>(r_lo) * HEAD_DIM, dp,
                w1, KV_HEADS, cudaMemcpyDeviceToHost, st));
            if (n2 > 0) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    bounce.data() + w1, swa_hp, src, dp,
                    w2, KV_HEADS, cudaMemcpyDeviceToHost, st));
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), swa_layer_b, off, last_advise)) return write_fail();
        }
    }

    // 5) 48 layers x 4 short-conv states
    if (d_conv_state_buf && conv_slot_bytes > 0) {
        ensure_bounce(conv_slot_bytes);
        INKD_CUDA_CHECK(cudaMemcpyAsync(bounce.data(), d_conv_state_buf, conv_slot_bytes, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), conv_slot_bytes, off, last_advise)) return write_fail();
    }

    // 6) 5L MTP KV caches + d_mtp_newest_f
    if (cfg.enable_mtp) {
        const size_t mtp_swa_b = static_cast<size_t>(SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t mtp_glob_b = static_cast<size_t>(kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        for (int l = 0; l < MTP_LAYERS; ++l) {
            const size_t nb = (l == 2) ? mtp_glob_b : mtp_swa_b;
            ensure_bounce(nb);
            for (int kv = 0; kv < 2; ++kv) {
                const uint16_t* src = (kv == 0) ? d_mtp_kc[l] : d_mtp_vc[l];
                INKD_CUDA_CHECK(cudaMemcpyAsync(bounce.data(), src, nb, cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                if (!fd_write_all(fd, bounce.data(), nb, off, last_advise)) return write_fail();
            }
        }
        const size_t nf_b = static_cast<size_t>(H) * sizeof(uint16_t);
        ensure_bounce(nf_b);
        INKD_CUDA_CHECK(cudaMemcpyAsync(bounce.data(), d_mtp_newest_f, nf_b, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), nf_b, off, last_advise)) return write_fail();
    }

    // 7) Optional embedded PromptCheckpoint (pre-<think> prompt end!)
    if (best_ckpt >= 0) {
        const auto& ck = prompt_ckpts[best_ckpt];
        if (!ck.img_spans.empty()) {
            if (!fd_write_all(fd, ck.img_spans.data(), ck.img_spans.size() * sizeof(ImageSpanMeta), off, last_advise)) return write_fail();
        }
        const size_t swa_tot = static_cast<size_t>(kNumSwaLayers) * 2ull * KV_HEADS * SWA_WIN * HEAD_DIM * sizeof(uint16_t);
        if (!fd_write_all(fd, ck.h_swa_kv, swa_tot, off, last_advise)) return write_fail();
        if (conv_slot_bytes > 0) {
            if (!fd_write_all(fd, ck.h_conv_state, conv_slot_bytes, off, last_advise)) return write_fail();
        }
        if (cfg.enable_mtp) {
            const size_t m_swa_tot = 4ull * 2ull * (SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            const size_t m_glb_tot = 2ull * (kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            if (!fd_write_all(fd, ck.h_mtp_swa_kv, m_swa_tot, off, last_advise)) return write_fail();
            if (!fd_write_all(fd, ck.h_mtp_glob_kv, m_glb_tot, off, last_advise)) return write_fail();
            if (!fd_write_all(fd, ck.h_mtp_newest_f, static_cast<size_t>(H) * sizeof(uint16_t), off, last_advise)) return write_fail();
        }
    }

    ::fdatasync(fd);
#ifdef __linux__
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bytes) *out_bytes = static_cast<size_t>(off);
    if (out_ms) *out_ms = ms;
    fprintf(stderr, "[inkd-kv-disk] Saved Bank-0 KV cache: pos=%d (ckpt=%d) -> %s (%.2f GiB in %.2fs, %.2f GB/s)\n",
            P, (best_ckpt >= 0 ? hdr.ckpt_pos : -1), path.c_str(),
            static_cast<double>(off) / double(1ull << 30), ms / 1000.0,
            (static_cast<double>(off) / 1e9) / std::max(ms / 1000.0, 1e-6));
    return true;
}

bool InklingEngine::load_bank0_kv_cache(
    const std::string& path,
    std::vector<int>& out_tokens,
    std::vector<ImageSpanMeta>& out_img_spans,
    size_t* out_bytes,
    double* out_ms
) {
    if (path.empty() || num_slots != 1) return false;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    auto t0 = std::chrono::steady_clock::now();
    off_t off = 0, last_advise = 0;
    auto fail = [&](const char* why) -> bool {
        fprintf(stderr, "[inkd-kv-disk] Skipping %s (%s)\n", path.c_str(), why);
        ::close(fd);
        return false;
    };

    KvDiskHeader hdr{};
    if (!fd_read_all(fd, &hdr, sizeof(hdr), off, last_advise)) return fail("truncated header");
    if (std::memcmp(hdr.magic, "INKDKV01", 8) != 0 || hdr.version != 1) return fail("magic/version mismatch");
    if (hdr.fingerprint != kv_disk_fingerprint()) return fail("fingerprint mismatch (model/adapter/config changed)");
    if (hdr.pos <= 0 || hdr.pos >= main_max_context_limit()) return fail("pos out of max_context");
    if (hdr.slab_bytes != ShadowKvManager::slab_bytes_per_layer()) return fail("slab_bytes mismatch");
    if (hdr.conv_slot_bytes != conv_slot_bytes) return fail("conv_slot_bytes mismatch");
    if (((hdr.flags & 1u) != 0) != dsa_enabled) return fail("dsa flag mismatch");
    if (((hdr.flags & 2u) != 0) != cfg.enable_mtp) return fail("mtp flag mismatch");

    if (active_kv_bank != 0) switch_kv_bank(0);
    if (!shadow_kv_active || !shadow_kv.initialized) return fail("shadow_kv not active");

    const int P = hdr.pos;
    const int expect_last_page = (P - 1) >> kShadowPageShift;
    const int expect_num_slabs = (expect_last_page >> kShadowSlabPageShift) + 1;
    const int expect_n_swa = P - std::max(0, P - SWA_WIN);
    if (hdr.num_slabs != expect_num_slabs) return fail("num_slabs mismatch");
    if (hdr.n_swa_saved != expect_n_swa) return fail("n_swa_saved mismatch");
    if (cfg.enable_mtp && hdr.mtp_pos != P) return fail("mtp_pos mismatch");
    out_tokens.resize(static_cast<size_t>(P));
    if (!fd_read_all(fd, out_tokens.data(), static_cast<size_t>(P) * sizeof(int), off, last_advise)) return fail("truncated tokens");
    out_img_spans.resize(hdr.num_img_spans);
    if (hdr.num_img_spans > 0) {
        if (!fd_read_all(fd, out_img_spans.data(), out_img_spans.size() * sizeof(ImageSpanMeta), off, last_advise)) return fail("truncated img_spans");
    }

    clear_prompt_checkpoints();
    reset_slot(0);
    ensure_kv_capacity(P + 16);

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    const int last_page = (P - 1) >> kShadowPageShift;
    const size_t sb = ShadowKvManager::slab_bytes_per_layer();
    for (int g = 0; g < 8; ++g) {
        shadow_kv.ensure_host_slabs(g, last_page);
        for (int s = 0; s < hdr.num_slabs; ++s) {
            if (!fd_read_all(fd, shadow_kv.host_slabs_h[g][s], sb, off, last_advise)) {
                reset_slot(0);
                return fail("truncated shadow slabs");
            }
        }
        shadow_kv.all_resident_contiguous[g] = false;
        shadow_kv.max_written_page[g] = last_page;
        shadow_kv.pinned_loc_lo[g] = 0;
        shadow_kv.pinned_loc_hi[g] = -1;
        shadow_kv.tail_page_dirty[g] = false;
        shadow_kv.d2h_pending[g] = false;
        shadow_kv.d2h_all_pinned[g] = false;
        shadow_kv.pull_pending[g] = false;
    }

    std::vector<uint8_t> bounce;
    auto ensure_bounce = [&](size_t nb) {
        if (bounce.size() < nb) bounce.resize(nb);
    };

    if (dsa_enabled) {
        const size_t ik_w = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t ik_dp = static_cast<size_t>(global_ring) * kDsaR * sizeof(__nv_fp8_e4m3);
        const size_t is_w = static_cast<size_t>(P) * sizeof(half);
        const size_t is_dp = static_cast<size_t>(global_ring) * sizeof(half);
        for (int g = 0; g < 8; ++g) {
            ensure_bounce(static_cast<size_t>(KV_HEADS) * ik_w);
            if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ik_w, off, last_advise)) { reset_slot(0); return fail("truncated dsa_idx_k"); }
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                d_dsa_idx_k[g], ik_dp, bounce.data(), ik_w, ik_w, KV_HEADS, cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));

            ensure_bounce(static_cast<size_t>(KV_HEADS) * is_w);
            if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * is_w, off, last_advise)) { reset_slot(0); return fail("truncated dsa_idx_ks"); }
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                d_dsa_idx_ks[g], is_dp, bounce.data(), is_w, is_w, KV_HEADS, cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));

            const int n_blks = hdr.dsa_prefix_blks_done[g];
            if (n_blks < 0 || n_blks + 1 > dsa_max_blks) { reset_slot(0); return fail("dsa_prefix_blks_done out of range"); }
            if (n_blks > 0) {
                const size_t ps_w = static_cast<size_t>(n_blks + 1) * HEAD_DIM * sizeof(float);
                const size_t ps_dp = static_cast<size_t>(dsa_max_blks) * HEAD_DIM * sizeof(float);
                ensure_bounce(static_cast<size_t>(KV_HEADS) * ps_w);
                if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) { reset_slot(0); return fail("truncated dsa_ksum"); }
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_dsa_ksum[g], ps_dp, bounce.data(), ps_w, ps_w, KV_HEADS, cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));

                if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) { reset_slot(0); return fail("truncated dsa_vsum"); }
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_dsa_vsum[g], ps_dp, bounce.data(), ps_w, ps_w, KV_HEADS, cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            }
        }
    }

    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = hdr.n_swa_saved;
    const size_t swa_hp = static_cast<size_t>(n_swa) * HEAD_DIM * sizeof(uint16_t);
    const size_t swa_layer_b = static_cast<size_t>(KV_HEADS) * swa_hp;
    ensure_bounce(swa_layer_b);
    for (int l = 0; l < kNumLayers; ++l) {
        if (dense[l].is_global) continue;
        const int ring_l = layer_swa_ring[l];
        const int r_lo = lo_swa % ring_l;
        const int n1 = std::min(n_swa, ring_l - r_lo);
        const int n2 = n_swa - n1;
        const size_t dp = static_cast<size_t>(ring_l) * HEAD_DIM * sizeof(uint16_t);
        const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
        const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
        for (int kv = 0; kv < 2; ++kv) {
            if (!fd_read_all(fd, bounce.data(), swa_layer_b, off, last_advise)) { reset_slot(0); return fail("truncated swa"); }
            uint16_t* dst = (kv == 0) ? d_kc[l] : d_vc[l];
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                dst + static_cast<size_t>(r_lo) * HEAD_DIM, dp, bounce.data(), swa_hp,
                w1, KV_HEADS, cudaMemcpyHostToDevice, st));
            if (n2 > 0) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    dst, dp, bounce.data() + w1, swa_hp,
                    w2, KV_HEADS, cudaMemcpyHostToDevice, st));
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        }
    }

    if (d_conv_state_buf && conv_slot_bytes > 0) {
        ensure_bounce(conv_slot_bytes);
        if (!fd_read_all(fd, bounce.data(), conv_slot_bytes, off, last_advise)) { reset_slot(0); return fail("truncated sconv"); }
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_state_buf, bounce.data(), conv_slot_bytes, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    }

    if (cfg.enable_mtp) {
        const size_t mtp_swa_b = static_cast<size_t>(SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t mtp_glob_b = static_cast<size_t>(kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        for (int l = 0; l < MTP_LAYERS; ++l) {
            const size_t nb = (l == 2) ? mtp_glob_b : mtp_swa_b;
            ensure_bounce(nb);
            for (int kv = 0; kv < 2; ++kv) {
                if (!fd_read_all(fd, bounce.data(), nb, off, last_advise)) { reset_slot(0); return fail("truncated mtp kv"); }
                uint16_t* dst = (kv == 0) ? d_mtp_kc[l] : d_mtp_vc[l];
                INKD_CUDA_CHECK(cudaMemcpyAsync(dst, bounce.data(), nb, cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            }
        }
        const size_t nf_b = static_cast<size_t>(H) * sizeof(uint16_t);
        ensure_bounce(nf_b);
        if (!fd_read_all(fd, bounce.data(), nf_b, off, last_advise)) { reset_slot(0); return fail("truncated mtp newest_f"); }
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_newest_f, bounce.data(), nf_b, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        mtp_pos = hdr.mtp_pos;
    }

    // Restore optional embedded PromptCheckpoint into prompt_ckpts[0]
    if ((hdr.flags & 4u) != 0 && hdr.ckpt_pos > 0 && hdr.ckpt_pos < P) {
        auto& ck = prompt_ckpts[0];
        const size_t swa_tot = static_cast<size_t>(kNumSwaLayers) * 2ull * KV_HEADS * SWA_WIN * HEAD_DIM * sizeof(uint16_t);
        const size_t m_swa_tot = 4ull * 2ull * (SWA_WIN + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        const size_t m_glb_tot = 2ull * (kMtpShadowGlobalWin + MTP_BLOCK) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        if (!ck.h_swa_kv) ck.h_swa_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(swa_tot));
        if (!ck.h_conv_state && conv_slot_bytes > 0) ck.h_conv_state = reinterpret_cast<float*>(alloc_pageable_aligned(conv_slot_bytes));
        if (cfg.enable_mtp) {
            if (!ck.h_mtp_swa_kv) ck.h_mtp_swa_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(m_swa_tot));
            if (!ck.h_mtp_glob_kv) ck.h_mtp_glob_kv = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(m_glb_tot));
            if (!ck.h_mtp_newest_f) ck.h_mtp_newest_f = reinterpret_cast<uint16_t*>(alloc_pageable_aligned(static_cast<size_t>(H) * sizeof(uint16_t)));
        }
        ck.img_spans.resize(hdr.ckpt_num_img_spans);
        bool ck_ok = true;
        if (hdr.ckpt_num_img_spans > 0) {
            ck_ok = ck_ok && fd_read_all(fd, ck.img_spans.data(), ck.img_spans.size() * sizeof(ImageSpanMeta), off, last_advise);
        }
        ck_ok = ck_ok && fd_read_all(fd, ck.h_swa_kv, swa_tot, off, last_advise);
        if (conv_slot_bytes > 0) ck_ok = ck_ok && fd_read_all(fd, ck.h_conv_state, conv_slot_bytes, off, last_advise);
        if (cfg.enable_mtp) {
            ck_ok = ck_ok && fd_read_all(fd, ck.h_mtp_swa_kv, m_swa_tot, off, last_advise);
            ck_ok = ck_ok && fd_read_all(fd, ck.h_mtp_glob_kv, m_glb_tot, off, last_advise);
            ck_ok = ck_ok && fd_read_all(fd, ck.h_mtp_newest_f, static_cast<size_t>(H) * sizeof(uint16_t), off, last_advise);
        }
        if (ck_ok) {
            ck.pos = hdr.ckpt_pos;
            ck.mtp_pos = hdr.ckpt_mtp_pos;
            for (int g = 0; g < 8; ++g) ck.dsa_prefix_blks_done[g] = hdr.ckpt_dsa_blks[g];
            ck.tokens.assign(out_tokens.begin(), out_tokens.begin() + hdr.ckpt_pos);
            ck.seq = ++prompt_ckpt_seq;
            ck.pinned = true;
            ck.valid = true;
        }
    }

#ifdef __linux__
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);

    cur_pos = P;
    slot_pos[0] = P;
    slot_last_p_loop[0] = 0.0f;
    slot_last_loop_action[0] = 0;
    for (int g = 0; g < 8; ++g) {
        slot_dsa_blks_done[0][g] = hdr.dsa_prefix_blks_done[g];
        dsa_prefix_blks_done[g] = hdr.dsa_prefix_blks_done[g];
    }
    if (cfg.enable_mtp && cfg.suffix_draft) {
        suffix_index.sync(out_tokens);
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bytes) *out_bytes = static_cast<size_t>(off);
    if (out_ms) *out_ms = ms;
    fprintf(stderr, "[inkd-kv-disk] Restored Bank-0 KV cache: pos=%d (ckpt=%d) from %s (%.2f GiB in %.2fs, %.2f GB/s)!\n",
            P, (prompt_ckpts[0].valid ? prompt_ckpts[0].pos : -1), path.c_str(),
            static_cast<double>(off) / double(1ull << 30), ms / 1000.0,
            (static_cast<double>(off) / 1e9) / std::max(ms / 1000.0, 1e-6));
    return true;
}

namespace {
struct SlotKvDiskHeader {
    char     magic[8];                 // "INKDSK01"
    uint32_t version;                  // 1
    uint32_t flags;                    // bit0=dsa, bit1=kv_fp8, bit2=loop_b5
    uint64_t model_fingerprint;
    uint64_t adapter_fingerprint;
    int32_t  pos;                      // Compacted live token count P
    int32_t  ring_cap;                 // Ring cap at save time (informational)
    int32_t  n_swa_saved;              // min(P, SWA_WIN)
    int32_t  kv_fp8;                   // 1 for FP8 global KV
    uint64_t conv_slot_bytes;          // Exact per-slot conv state bytes
    int32_t  dsa_prefix_blks_done[8];  // Completed DSA causal prefix blocks
    uint64_t payload_bytes;            // Exact byte count after this 112-byte header
    uint64_t reserved[2];
};
static_assert(sizeof(SlotKvDiskHeader) == 112, "SlotKvDiskHeader must be exactly 112 bytes");
}  // namespace

bool InklingEngine::save_slot_kv_cache(
    int slot,
    const std::string& path,
    const std::vector<int>& tokens,
    size_t* out_bytes,
    double* out_ms
) {
    if (out_bytes) *out_bytes = 0;
    if (out_ms) *out_ms = 0.0;
    if (path.empty() || !elastic_b1.enabled) return false;
    if (slot < 0 || slot >= elastic_b1.max_slots) return false;

    auto t0 = std::chrono::steady_clock::now();
    const int prev_bank = active_kv_bank;
    struct BankGuard {
        InklingEngine* e;
        int prev;
        ~BankGuard() {
            if (e && e->active_kv_bank != prev) e->switch_kv_bank(prev);
        }
    } guard{this, prev_bank};
    if (active_kv_bank != 1) switch_kv_bank(1);

    const auto& sl = elastic_b1.slots[slot];
    const int P = slot_pos[slot];
    if (!sl.allocated || P <= 0 || static_cast<int>(tokens.size()) != P) {
        return false;
    }

    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = P - lo_swa;
    const size_t tok_b = static_cast<size_t>(P) * sizeof(int);
    const size_t fp8_w = static_cast<size_t>(P) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t sf_w  = static_cast<size_t>(P) * sizeof(half);
    const size_t ik_w  = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t swa_hp = static_cast<size_t>(n_swa) * HEAD_DIM * sizeof(uint16_t);
    const size_t swa_layer_b = static_cast<size_t>(KV_HEADS) * swa_hp;

    size_t payload_b = tok_b;
    for (int g = 0; g < 8; ++g) {
        payload_b += 2ull * static_cast<size_t>(KV_HEADS) * fp8_w;
        payload_b += 2ull * static_cast<size_t>(KV_HEADS) * sf_w;
        if (dsa_enabled) {
            payload_b += static_cast<size_t>(KV_HEADS) * ik_w;
            payload_b += static_cast<size_t>(KV_HEADS) * sf_w;
            const int nb = slot_dsa_blks_done[slot][g];
            if (nb > 0) {
                payload_b += 2ull * static_cast<size_t>(KV_HEADS) * static_cast<size_t>(nb + 1) * HEAD_DIM * sizeof(float);
            }
        }
    }
    payload_b += static_cast<size_t>(ElasticBank1Pool::kNumLocalLayers) * 2ull * swa_layer_b;
    payload_b += conv_slot_bytes;

    SlotKvDiskHeader hdr{};
    std::memcpy(hdr.magic, "INKDSK01", 8);
    hdr.version = 1;
    hdr.flags = (dsa_enabled ? 1u : 0u) | (cfg.kv_fp8 ? 2u : 0u) | (loop_b5.active ? 4u : 0u);
    hdr.model_fingerprint = model_disk_fingerprint();
    hdr.adapter_fingerprint = adapter_disk_fingerprint();
    hdr.pos = P;
    hdr.ring_cap = sl.ring;
    hdr.n_swa_saved = n_swa;
    hdr.kv_fp8 = cfg.kv_fp8 ? 1 : 0;
    hdr.conv_slot_bytes = conv_slot_bytes;
    for (int g = 0; g < 8; ++g) hdr.dsa_prefix_blks_done[g] = slot_dsa_blks_done[slot][g];
    hdr.payload_bytes = payload_b;

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[inkd-b1-disk] Failed to open %s for writing\n", tmp_path.c_str());
        return false;
    }

    off_t off = 0, last_advise = 0;
    auto write_fail = [&]() -> bool {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    };

    if (!fd_write_all(fd, &hdr, sizeof(hdr), off, last_advise)) return write_fail();
    if (!fd_write_all(fd, tokens.data(), tok_b, off, last_advise)) return write_fail();

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    std::vector<uint8_t> bounce;
    auto ensure_bounce = [&](size_t nb) { if (bounce.size() < nb) bounce.resize(nb); };

    // 1) Compacted [0..P) Global FP8 + DSA across 8 global layers
    const size_t fp8_dp = static_cast<size_t>(sl.ring) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t sf_dp  = static_cast<size_t>(sl.ring) * sizeof(half);
    const size_t ik_dp  = static_cast<size_t>(sl.ring) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t ps_dp  = static_cast<size_t>(sl.dsa_max_blks) * HEAD_DIM * sizeof(float);
    for (int g = 0; g < 8; ++g) {
        ensure_bounce(static_cast<size_t>(KV_HEADS) * fp8_w);
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), fp8_w, sl.d_kc_fp8[g], fp8_dp, fp8_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * fp8_w, off, last_advise)) return write_fail();

        INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), fp8_w, sl.d_vc_fp8[g], fp8_dp, fp8_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * fp8_w, off, last_advise)) return write_fail();

        ensure_bounce(static_cast<size_t>(KV_HEADS) * sf_w);
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), sf_w, sl.d_kc_sf[g], sf_dp, sf_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) return write_fail();

        INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), sf_w, sl.d_vc_sf[g], sf_dp, sf_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) return write_fail();

        if (dsa_enabled) {
            ensure_bounce(static_cast<size_t>(KV_HEADS) * ik_w);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), ik_w, sl.d_dsa_idx_k[g], ik_dp, ik_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ik_w, off, last_advise)) return write_fail();

            ensure_bounce(static_cast<size_t>(KV_HEADS) * sf_w);
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), sf_w, sl.d_dsa_idx_ks[g], sf_dp, sf_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) return write_fail();

            const int nb = slot_dsa_blks_done[slot][g];
            if (nb > 0) {
                const size_t ps_w = static_cast<size_t>(nb + 1) * HEAD_DIM * sizeof(float);
                ensure_bounce(static_cast<size_t>(KV_HEADS) * ps_w);
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), ps_w, sl.d_dsa_ksum[g], ps_dp, ps_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) return write_fail();

                INKD_CUDA_CHECK(cudaMemcpy2DAsync(bounce.data(), ps_w, sl.d_dsa_vsum[g], ps_dp, ps_w, KV_HEADS, cudaMemcpyDeviceToHost, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
                if (!fd_write_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) return write_fail();
            }
        }
    }

    // 2) Compacted trailing min(P, SWA_WIN) tokens across all 40 local SWA layers (includes B5-SWA L30..34!)
    const int r_lo = lo_swa % SWA_RING;
    const int n1 = std::min(n_swa, SWA_RING - r_lo);
    const int n2 = n_swa - n1;
    const size_t swa_dp = static_cast<size_t>(SWA_RING) * HEAD_DIM * sizeof(uint16_t);
    const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
    const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
    ensure_bounce(swa_layer_b);
    for (int li = 0; li < ElasticBank1Pool::kNumLocalLayers; ++li) {
        for (int kv = 0; kv < 2; ++kv) {
            const uint16_t* src = sl.d_swa_slab + static_cast<size_t>(2 * li + kv) * swa_slot_elems;
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                bounce.data(), swa_hp, src + static_cast<size_t>(r_lo) * HEAD_DIM, swa_dp,
                w1, KV_HEADS, cudaMemcpyDeviceToHost, st));
            if (n2 > 0) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    bounce.data() + w1, swa_hp, src, swa_dp,
                    w2, KV_HEADS, cudaMemcpyDeviceToHost, st));
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            if (!fd_write_all(fd, bounce.data(), swa_layer_b, off, last_advise)) return write_fail();
        }
    }

    // 3) Per-slot 192 short-conv states (gathered from [site][slot][3*C] layout into contiguous conv_slot_bytes!)
    ensure_bounce(conv_slot_bytes);
    size_t c_off = 0;
    auto pull_conv = [&](const float* base_ptr, int C) {
        const size_t nb = 3ull * static_cast<size_t>(C) * sizeof(float);
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            bounce.data() + c_off,
            base_ptr + static_cast<size_t>(slot) * 3ull * static_cast<size_t>(C),
            nb, cudaMemcpyDeviceToHost, st));
        c_off += nb;
    };
    for (int l = 0; l < kNumLayers; ++l) {
        pull_conv(d_conv_k[l], KV_DIM);
        pull_conv(d_conv_v[l], KV_DIM);
        pull_conv(d_conv_a[l], H);
        pull_conv(d_conv_m[l], H);
    }
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    if (!fd_write_all(fd, bounce.data(), conv_slot_bytes, off, last_advise)) return write_fail();

    ::fdatasync(fd);
#ifdef __linux__
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bytes) *out_bytes = static_cast<size_t>(off);
    if (out_ms) *out_ms = ms;
    fprintf(stderr, "[inkd-b1-disk] Saved Bank-1 slot=%d pos=%d (ring=%d) -> %s (%.1f MiB in %.1fms)\n",
            slot, P, sl.ring, path.c_str(), static_cast<double>(off) / double(1ull << 20), ms);
    return true;
}

bool InklingEngine::load_slot_kv_cache(
    int slot,
    const std::string& path,
    int min_ring,
    std::vector<int>& out_tokens,
    size_t* out_bytes,
    double* out_ms,
    std::string* out_err,
    bool* out_stale
) {
    if (out_bytes) *out_bytes = 0;
    if (out_ms) *out_ms = 0.0;
    if (out_stale) *out_stale = false;
    auto fail = [&](const char* why, bool stale, int fd_close = -1) -> bool {
        if (fd_close >= 0) ::close(fd_close);
        if (out_err) *out_err = why;
        if (out_stale) *out_stale = stale;
        fprintf(stderr, "[inkd-b1-disk] Skipping %s (%s)\n", path.c_str(), why);
        return false;
    };
    if (path.empty() || !elastic_b1.enabled) return fail("elastic bank1 disabled", false);
    if (slot < 0 || slot >= elastic_b1.max_slots) return fail("slot out of range", false);

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail("open failed", false);

    struct stat fst{};
    if (::fstat(fd, &fst) != 0) return fail("fstat failed", false, fd);

    auto t0 = std::chrono::steady_clock::now();
    off_t off = 0, last_advise = 0;

    SlotKvDiskHeader hdr{};
    if (!fd_read_all(fd, &hdr, sizeof(hdr), off, last_advise)) return fail("truncated header", true, fd);
    if (std::memcmp(hdr.magic, "INKDSK01", 8) != 0 || hdr.version != 1) return fail("magic/version mismatch", true, fd);
    if (hdr.model_fingerprint != model_disk_fingerprint()) return fail("model_fingerprint mismatch", true, fd);
    if (hdr.adapter_fingerprint != adapter_disk_fingerprint()) return fail("adapter_fingerprint mismatch", true, fd);
    if (hdr.pos <= 0 || hdr.pos >= elastic_b1.total_context) return fail("pos out of bank1 total_context", true, fd);
    if (hdr.kv_fp8 != (cfg.kv_fp8 ? 1 : 0)) return fail("kv_fp8 mismatch", true, fd);
    if (((hdr.flags & 1u) != 0) != dsa_enabled) return fail("dsa flag mismatch", true, fd);
    if (hdr.conv_slot_bytes != conv_slot_bytes) return fail("conv_slot_bytes mismatch", true, fd);
    if (static_cast<uint64_t>(fst.st_size) != sizeof(hdr) + hdr.payload_bytes) return fail("file size mismatch", true, fd);

    const int P = hdr.pos;
    const int expect_n_swa = P - std::max(0, P - SWA_WIN);
    if (hdr.n_swa_saved != expect_n_swa) return fail("n_swa_saved mismatch", true, fd);

    out_tokens.resize(static_cast<size_t>(P));
    if (!fd_read_all(fd, out_tokens.data(), static_cast<size_t>(P) * sizeof(int), off, last_advise)) {
        return fail("truncated tokens", true, fd);
    }

    const int prev_bank = active_kv_bank;
    struct BankGuard {
        InklingEngine* e;
        int prev;
        ~BankGuard() {
            if (e && e->active_kv_bank != prev) e->switch_kv_bank(prev);
        }
    } guard{this, prev_bank};
    if (active_kv_bank != 1) switch_kv_bank(1);

    const int want_ring = std::max(std::max(elastic_b1.init_ring, P + 2), min_ring);
    ensure_elastic_slot_capacity(slot, want_ring);
    reset_slot(slot);
    auto& sl = elastic_b1.slots[slot];

    cudaStream_t st = compute_stream ? compute_stream : cudaStream_t(0);
    std::vector<uint8_t> bounce;
    auto ensure_bounce = [&](size_t nb) { if (bounce.size() < nb) bounce.resize(nb); };

    const size_t fp8_w  = static_cast<size_t>(P) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t sf_w   = static_cast<size_t>(P) * sizeof(half);
    const size_t ik_w   = static_cast<size_t>(P) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t fp8_dp = static_cast<size_t>(sl.ring) * HEAD_DIM * sizeof(__nv_fp8_e4m3);
    const size_t sf_dp  = static_cast<size_t>(sl.ring) * sizeof(half);
    const size_t ik_dp  = static_cast<size_t>(sl.ring) * kDsaR * sizeof(__nv_fp8_e4m3);
    const size_t ps_dp  = static_cast<size_t>(sl.dsa_max_blks) * HEAD_DIM * sizeof(float);

    for (int g = 0; g < 8; ++g) {
        ensure_bounce(static_cast<size_t>(KV_HEADS) * fp8_w);
        if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * fp8_w, off, last_advise)) { reset_slot(slot); return fail("truncated kc_fp8", true, fd); }
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_kc_fp8[g], fp8_dp, bounce.data(), fp8_w, fp8_w, KV_HEADS, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));

        if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * fp8_w, off, last_advise)) { reset_slot(slot); return fail("truncated vc_fp8", true, fd); }
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_vc_fp8[g], fp8_dp, bounce.data(), fp8_w, fp8_w, KV_HEADS, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));

        ensure_bounce(static_cast<size_t>(KV_HEADS) * sf_w);
        if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) { reset_slot(slot); return fail("truncated kc_sf", true, fd); }
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_kc_sf[g], sf_dp, bounce.data(), sf_w, sf_w, KV_HEADS, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));

        if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) { reset_slot(slot); return fail("truncated vc_sf", true, fd); }
        INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_vc_sf[g], sf_dp, bounce.data(), sf_w, sf_w, KV_HEADS, cudaMemcpyHostToDevice, st));
        INKD_CUDA_CHECK(cudaStreamSynchronize(st));

        if (dsa_enabled) {
            ensure_bounce(static_cast<size_t>(KV_HEADS) * ik_w);
            if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ik_w, off, last_advise)) { reset_slot(slot); return fail("truncated dsa_idx_k", true, fd); }
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_dsa_idx_k[g], ik_dp, bounce.data(), ik_w, ik_w, KV_HEADS, cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));

            ensure_bounce(static_cast<size_t>(KV_HEADS) * sf_w);
            if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * sf_w, off, last_advise)) { reset_slot(slot); return fail("truncated dsa_idx_ks", true, fd); }
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_dsa_idx_ks[g], sf_dp, bounce.data(), sf_w, sf_w, KV_HEADS, cudaMemcpyHostToDevice, st));
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));

            const int nb = hdr.dsa_prefix_blks_done[g];
            if (nb < 0 || nb + 1 > sl.dsa_max_blks) { reset_slot(slot); return fail("dsa_prefix_blks_done out of range", true, fd); }
            if (nb > 0) {
                const size_t ps_w = static_cast<size_t>(nb + 1) * HEAD_DIM * sizeof(float);
                ensure_bounce(static_cast<size_t>(KV_HEADS) * ps_w);
                if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) { reset_slot(slot); return fail("truncated dsa_ksum", true, fd); }
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_dsa_ksum[g], ps_dp, bounce.data(), ps_w, ps_w, KV_HEADS, cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));

                if (!fd_read_all(fd, bounce.data(), static_cast<size_t>(KV_HEADS) * ps_w, off, last_advise)) { reset_slot(slot); return fail("truncated dsa_vsum", true, fd); }
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(sl.d_dsa_vsum[g], ps_dp, bounce.data(), ps_w, ps_w, KV_HEADS, cudaMemcpyHostToDevice, st));
                INKD_CUDA_CHECK(cudaStreamSynchronize(st));
            }
        }
    }

    const int lo_swa = std::max(0, P - SWA_WIN);
    const int n_swa = hdr.n_swa_saved;
    const int r_lo = lo_swa % SWA_RING;
    const int n1 = std::min(n_swa, SWA_RING - r_lo);
    const int n2 = n_swa - n1;
    const size_t swa_hp = static_cast<size_t>(n_swa) * HEAD_DIM * sizeof(uint16_t);
    const size_t swa_layer_b = static_cast<size_t>(KV_HEADS) * swa_hp;
    const size_t swa_dp = static_cast<size_t>(SWA_RING) * HEAD_DIM * sizeof(uint16_t);
    const size_t w1 = static_cast<size_t>(n1) * HEAD_DIM * sizeof(uint16_t);
    const size_t w2 = static_cast<size_t>(n2) * HEAD_DIM * sizeof(uint16_t);
    ensure_bounce(swa_layer_b);
    for (int li = 0; li < ElasticBank1Pool::kNumLocalLayers; ++li) {
        for (int kv = 0; kv < 2; ++kv) {
            if (!fd_read_all(fd, bounce.data(), swa_layer_b, off, last_advise)) { reset_slot(slot); return fail("truncated swa", true, fd); }
            uint16_t* dst = sl.d_swa_slab + static_cast<size_t>(2 * li + kv) * swa_slot_elems;
            INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                dst + static_cast<size_t>(r_lo) * HEAD_DIM, swa_dp, bounce.data(), swa_hp,
                w1, KV_HEADS, cudaMemcpyHostToDevice, st));
            if (n2 > 0) {
                INKD_CUDA_CHECK(cudaMemcpy2DAsync(
                    dst, swa_dp, bounce.data() + w1, swa_hp,
                    w2, KV_HEADS, cudaMemcpyHostToDevice, st));
            }
            INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        }
    }

    ensure_bounce(conv_slot_bytes);
    if (!fd_read_all(fd, bounce.data(), conv_slot_bytes, off, last_advise)) { reset_slot(slot); return fail("truncated sconv", true, fd); }
    size_t c_off = 0;
    auto push_conv = [&](float* base_ptr, int C) {
        const size_t nb = 3ull * static_cast<size_t>(C) * sizeof(float);
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            base_ptr + static_cast<size_t>(slot) * 3ull * static_cast<size_t>(C),
            bounce.data() + c_off, nb, cudaMemcpyHostToDevice, st));
        c_off += nb;
    };
    for (int l = 0; l < kNumLayers; ++l) {
        push_conv(d_conv_k[l], KV_DIM);
        push_conv(d_conv_v[l], KV_DIM);
        push_conv(d_conv_a[l], H);
        push_conv(d_conv_m[l], H);
    }
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));

#ifdef __linux__
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);

    slot_pos[slot] = P;
    sl.pos = P;
    slot_last_p_loop[slot] = 0.0f;
    slot_last_loop_action[slot] = 0;
    sl.last_p_loop = 0.0f;
    sl.last_loop_action = 0;
    for (int g = 0; g < 8; ++g) {
        slot_dsa_blks_done[slot][g] = hdr.dsa_prefix_blks_done[g];
        sl.dsa_blks_done[g] = hdr.dsa_prefix_blks_done[g];
    }
    if (slot == 0) {
        cur_pos = P;
        for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = hdr.dsa_prefix_blks_done[g];
    }
    if (static_cast<size_t>(slot) < slot_suffix_indices.size()) {
        slot_suffix_indices[static_cast<size_t>(slot)].clear();
        slot_suffix_indices[static_cast<size_t>(slot)].push_range(out_tokens.data(), out_tokens.size());
        slot_suffix_policies[static_cast<size_t>(slot)].reset();
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bytes) *out_bytes = static_cast<size_t>(off);
    if (out_ms) *out_ms = ms;
    fprintf(stderr, "[inkd-b1-disk] Revived Bank-1 slot=%d pos=%d (ring=%d) from %s (%.1f MiB in %.1fms)!\n",
            slot, P, sl.ring, path.c_str(), static_cast<double>(off) / double(1ull << 20), ms);
    return true;
}

}  // namespace inkd
