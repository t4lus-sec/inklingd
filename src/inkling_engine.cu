#include "inkling_engine.hpp"
#include "tf_launchers.hpp"
#include "inkd_kernels.cuh"
#include "inkd_dsa.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/stat.h>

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

InklingEngine::~InklingEngine() {
    if (compute_stream) cudaStreamSynchronize(compute_stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    if (copy_stream2) cudaStreamSynchronize(copy_stream2);
    if (d2h_stream) cudaStreamSynchronize(d2h_stream);
    if (pick_stream) cudaStreamSynchronize(pick_stream);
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
    if (d_vocab_blk_val) cudaFree(d_vocab_blk_val);
    if (d_vocab_blk_val2) cudaFree(d_vocab_blk_val2);
    if (d_vocab_blk_id) cudaFree(d_vocab_blk_id);
    if (d_mtp_margin) cudaFree(d_mtp_margin);
    if (h_mtp_margin_pin) cudaFreeHost(h_mtp_margin_pin);
    if (mtp.d_fold) cudaFree(mtp.d_fold);
    if (mtp.d_fold_fp8) cudaFree(mtp.d_fold_fp8);
    if (mtp.d_fold_s) cudaFree(mtp.d_fold_s);
    if (mtp.d_fbias) cudaFree(mtp.d_fbias);
    if (cublas) cublasDestroy(cublas);
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    if (d_one_f32) cudaFree(d_one_f32);
    if (pick_ready_ev) cudaEventDestroy(pick_ready_ev);
    if (pick_d2h_ev) cudaEventDestroy(pick_d2h_ev);
    if (la_ready_ev) cudaEventDestroy(la_ready_ev);
    if (la_d2h_ev) cudaEventDestroy(la_d2h_ev);
    if (stage_gu_ready_ev) cudaEventDestroy(stage_gu_ready_ev);
    if (stage_ready_ev) cudaEventDestroy(stage_ready_ev);
    if (down_done_ev) cudaEventDestroy(down_done_ev);
    if (d2h_evict_ev) cudaEventDestroy(d2h_evict_ev);
    for (int w = 0; w < kMaxPrefillWaves; ++w) {
        if (wave_ready_ev[w]) cudaEventDestroy(wave_ready_ev[w]);
        if (wave_aux_ev[w]) cudaEventDestroy(wave_aux_ev[w]);
    }
    if (compute_stream) cudaStreamDestroy(compute_stream);
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (copy_stream2) cudaStreamDestroy(copy_stream2);
    if (d2h_stream) cudaStreamDestroy(d2h_stream);
    if (pick_stream) cudaStreamDestroy(pick_stream);
    if (h_embed) cudaFreeHost(h_embed);
    if (h_emb_pin) cudaFreeHost(h_emb_pin);
    if (h_rpos_pin) cudaFreeHost(h_rpos_pin);
    if (h_rseg_pin) cudaFreeHost(h_rseg_pin);
    if (h_seg_pin) cudaFreeHost(h_seg_pin);
    if (h_tiles_pin) cudaFreeHost(h_tiles_pin);
    if (h_greedy_pin) cudaFreeHost(h_greedy_pin);
    if (h_mtp_walk_pin) cudaFreeHost(h_mtp_walk_pin);
    if (h_la_pick_pin) cudaFreeHost(h_la_pick_pin);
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
    if (d_shared_arena) cudaFree(d_shared_arena);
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
    // Upload temporary BF16 -> quantize on GPU -> free temporary BF16!
    uint16_t* tmp = nullptr;
    INKD_CUDA_CHECK(cudaMalloc(&tmp, bf16_bytes));
    INKD_CUDA_CHECK(cudaMemcpy(tmp, h_bf16, bf16_bytes, cudaMemcpyHostToDevice));
    if (fmt == DenseFormat::NF12) {
        int ng = K / 32;
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nf12_q, static_cast<size_t>(N) * ng * 12 * sizeof(uint32_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nf12_s, static_cast<size_t>(N) * ng * sizeof(half)));
        dim3 grid(N, (ng + 127) / 128, 1);  // grid.x supports N > 65535 (unembed N=201024!)
        ink_quantize_nf12<<<grid, 128>>>(tmp, out.d_nf12_q, out.d_nf12_s, N, K);
        INKD_CUDA_CHECK(cudaGetLastError());
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else if (fmt == DenseFormat::NVFP4) {
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_q, static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_s, static_cast<size_t>(N) * (K / 16) * sizeof(uint8_t)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_nvfp4_g, static_cast<size_t>(N) * sizeof(float)));
        ink_quantize_nvfp4<<<N, 256>>>(tmp, out.d_nvfp4_q, out.d_nvfp4_s, out.d_nvfp4_g, N, K);
        INKD_CUDA_CHECK(cudaGetLastError());
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else if (fmt == DenseFormat::MXFP8) {
        out.mxfp8_s_bytes = ink_mxfp8_scale_bytes(N, K);
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8, static_cast<size_t>(N) * K * sizeof(__nv_fp8_e4m3)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_mxfp8_s, out.mxfp8_s_bytes));
        INKD_CUDA_CHECK(cudaMemset(out.d_mxfp8_s, 127, out.mxfp8_s_bytes));
        dim3 grid(((K >> 2) + 255) / 256, N, 1);
        ink_quantize_mxfp8_2d<<<grid, 256>>>(tmp, out.d_fp8, out.d_mxfp8_s, N, K);
        INKD_CUDA_CHECK(cudaGetLastError());
        INKD_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8, static_cast<size_t>(N) * K * sizeof(__nv_fp8_e4m3)));
        INKD_CUDA_CHECK(cudaMalloc(&out.d_fp8_s, static_cast<size_t>(N) * sizeof(float)));
        ink_quantize_fp8_rowwise<<<N, 256>>>(tmp, out.d_fp8, out.d_fp8_s, N, K);
        INKD_CUDA_CHECK(cudaGetLastError());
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
    // Native Blackwell sm_120a MXFP8 (VEC32_UE8M0) Tensor Core GEMM (737.6 TFLOPS, hardware block-32 scaling -> ZERO post-scale!)
    cublasLtMatmulDesc_t desc;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.d_mxfp8_s, sizeof(w.d_mxfp8_s)));
    INKD_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));

    cublasLtMatrixLayout_t lA, lB, lC, lD;
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, w.K, w.N, w.K));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, w.K, M, w.K));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, w.N, M, w.N));
    INKD_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_16BF, w.N, M, w.N));

    const size_t ws_sz = 32ull << 20;
    const uint64_t key = (1ull << 63) ^ (static_cast<uint64_t>(w.N) << 36) ^ (static_cast<uint64_t>(M) << 18) ^ static_cast<uint64_t>(w.K);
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
        if (ret == 0) throw std::runtime_error("No cublasLt MXFP8 heuristic found");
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
        if (M <= 8) {
            int blocks = (w.N + 3) / 4;
            if (M == 1)
                ink_nf12_gemv<1><<<blocks, 128, 0, st>>>(d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M <= 4)
                ink_nf12_gemv<4><<<blocks, 128, 0, st>>>(d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 6)
                ink_nf12_gemv<6><<<blocks, 128, 0, st>>>(d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else if (M == 7)
                ink_nf12_gemv<7><<<blocks, 128, 0, st>>>(d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
            else
                ink_nf12_gemv<8><<<blocks, 128, 0, st>>>(d_x, w.d_nf12_q, w.d_nf12_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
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
        if (M == 1) {
            int blocks = (w.N + 3) / 4;
            ink_nvfp4_gemv<1><<<blocks, 128, 0, st>>>(d_x, w.d_nvfp4_q, w.d_nvfp4_s, w.d_nvfp4_g, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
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
            int blocks = (w.N + 3) / 4;
            ink_mxfp8_gemv_1r<1><<<blocks, 128, 0, st>>>(d_x, w.d_fp8, w.d_mxfp8_s, d_y, M, w.N, w.K, out_f32 ? 1 : 0);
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
        } else if (!out_f32 && M >= 128 && (M % 128) == 0 && (w.N % 16) == 0 && (w.K % 32) == 0) {
            dim3 qg(((w.K >> 2) + 255) / 256, M, 1);
            ink_quantize_mxfp8_2d<<<qg, 256, 0, st>>>(d_x, d_x_fp8, d_x_mxfp8_s, M, w.K);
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
        if (M >= 2 && w.N >= 2048) {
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

    // Host-pinned embed.weight (1.73 GiB -> saves VRAM for experts!)
    {
        auto it = idx.at("model.llm.embed.weight");
        size_t nb = it.second.nbytes();
        INKD_CUDA_CHECK(cudaHostAlloc(&h_embed, nb, cudaHostAllocDefault));
        std::memcpy(h_embed, shards[it.first].data_ptr(it.second), nb);
    }
    upload_raw("model.llm.embed_norm.weight", reinterpret_cast<void**>(&d_embed_norm));
    upload_raw("model.llm.norm.weight", reinterpret_cast<void**>(&d_final_norm));
    upload_raw("model.llm.attn_res.output_query", reinterpret_cast<void**>(&d_output_query));
    // Unembed uses BF16 (when dense_fmt=BF16) or NF12 (even when dense_fmt=FP8/NVFP4 -> sharp logits!)
    const uint16_t* h_unembed = reinterpret_cast<const uint16_t*>(get_ptr("model.llm.unembed.weight"));
    DenseFormat unembed_fmt = (cfg.dense_fmt == DenseFormat::BF16) ? DenseFormat::BF16 : DenseFormat::NF12;
    make_linear(h_unembed, VOCAB, H, unembed_fmt, unembed);
    if (cfg.enable_mtp) {
        if (unembed.d_bf16) {
            d_unembed_bf16_init = unembed.d_bf16;
        } else {
            size_t nb = static_cast<size_t>(UNPADDED_VOCAB) * H * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&d_unembed_bf16_init, nb));
            INKD_CUDA_CHECK(cudaMemcpy(d_unembed_bf16_init, h_unembed, nb, cudaMemcpyHostToDevice));
        }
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
        }
        snprintf(kn, sizeof(kn), "model.llm.attn_res.mlp_queries.%d", l);
        upload_raw(kn, reinterpret_cast<void**>(&ly.d_mlp_q));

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
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkd-dense] Loaded 48L dense backbone (fmt=%d, %.2f GiB VRAM, embed host-pinned) in %.1fs\n",
            static_cast<int>(cfg.dense_fmt), dense_vram / double(1ull << 30), dt);
}

void InklingEngine::load_mtp_weights() {
    auto t0 = std::chrono::steady_clock::now();
    MappedSafetensors ms;
    ms.open_file(cfg.model_dir + "/mtp.safetensors", 0, true);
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

    // Fold phi = unembed @ hidden_out.weight ([UNPADDED_VOCAB, 256] BF16, 102 MB) and fbias = unembed @ hidden_out.bias!
    // Eliminates 7x sequential 1.84 GB unembed GEMVs per Block-8 draft!
    INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold, static_cast<size_t>(UNPADDED_VOCAB) * MTP_RANK * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fbias, static_cast<size_t>(UNPADDED_VOCAB) * sizeof(uint16_t)));
    {
        float alpha = 1.0f, beta = 0.0f;
        INKD_CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));
        // Col-major: fold^T[256, nv] = hidden_out_w^T[256, H] @ unembed^T[H, nv]
        INKD_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            MTP_RANK, UNPADDED_VOCAB, H, &alpha,
            mtp.d_hidden_out_w, CUDA_R_16BF, MTP_RANK,
            d_unembed_bf16_init, CUDA_R_16BF, H, &beta,
            mtp.d_fold, CUDA_R_16BF, MTP_RANK,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // Col-major: fbias[nv, 1] = unembed[nv, H] @ hidden_out_b[H, 1]
        INKD_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            UNPADDED_VOCAB, 1, H, &alpha,
            d_unembed_bf16_init, CUDA_R_16BF, H,
            mtp.d_hidden_out_b, CUDA_R_16BF, H, &beta,
            mtp.d_fbias, CUDA_R_16BF, UNPADDED_VOCAB,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (d_unembed_bf16_init && d_unembed_bf16_init != unembed.d_bf16) {
            cudaFree(d_unembed_bf16_init);
        }
        d_unembed_bf16_init = nullptr;
        // Optional FP8 quantization of folded phi (default false = exact BF16 vec4 for max MTP acceptance!)
        if (cfg.fold_fp8 && cfg.mtp_fmt != DenseFormat::BF16) {
            INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold_fp8, static_cast<size_t>(UNPADDED_VOCAB) * MTP_RANK * sizeof(__nv_fp8_e4m3)));
            INKD_CUDA_CHECK(cudaMalloc(&mtp.d_fold_s, static_cast<size_t>(UNPADDED_VOCAB) * sizeof(float)));
            ink_quantize_fp8_rowwise<<<UNPADDED_VOCAB, 256, 0, compute_stream>>>(mtp.d_fold, mtp.d_fold_fp8, mtp.d_fold_s, UNPADDED_VOCAB, MTP_RANK);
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
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkd-mtp] Loaded 5L Block-8 DSpark drafter (fmt=%d, %.2f GiB linear VRAM) in %.1fs\n",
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

void InklingEngine::alloc_workspace() {
    global_ring = ((cfg.max_context + 63) / 64) * 64;
    const int R = cfg.max_batch_rows;
    const int P = R * kTopK;

    // KV caches & contiguous conv states + MTP rewind backup/hist buffers
    size_t kv_bytes = 0;
    const size_t per_layer_conv_floats = 3ull * (KV_DIM + KV_DIM + H + H);
    const size_t per_layer_hist_floats = static_cast<size_t>(MTP_BLOCK) * (KV_DIM + KV_DIM + H + H);
    conv_state_bytes = static_cast<size_t>(kNumLayers) * per_layer_conv_floats * sizeof(float);
    const size_t conv_hist_bytes = static_cast<size_t>(kNumLayers) * per_layer_hist_floats * sizeof(float);
    INKD_CUDA_CHECK(cudaMalloc(&d_conv_state_buf, conv_state_bytes));
    INKD_CUDA_CHECK(cudaMalloc(&d_conv_bak_buf, conv_state_bytes));
    INKD_CUDA_CHECK(cudaMalloc(&d_conv_hist_buf, conv_hist_bytes));

    std::vector<InkRewindSite> h_sites;
    h_sites.reserve(kNumLayers * 4);
    size_t state_off_f = 0;
    size_t hist_off_f = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        int ring = dense[l].is_global ? global_ring : SWA_RING;
        if (dense[l].is_global && cfg.kv_fp8) {
            int g = l / 6;
            size_t nb_fp8 = static_cast<size_t>(KV_HEADS) * ring * HEAD_DIM * sizeof(__nv_fp8_e4m3);
            size_t nb_sf  = static_cast<size_t>(KV_HEADS) * ring * sizeof(half);
            INKD_CUDA_CHECK(cudaMalloc(&d_kc_fp8[g], nb_fp8));
            INKD_CUDA_CHECK(cudaMalloc(&d_kc_sf[g], nb_sf));
            INKD_CUDA_CHECK(cudaMalloc(&d_vc_fp8[g], nb_fp8));
            INKD_CUDA_CHECK(cudaMalloc(&d_vc_sf[g], nb_sf));
            kv_bytes += 2 * (nb_fp8 + nb_sf);
        } else {
            size_t nb = static_cast<size_t>(KV_HEADS) * ring * HEAD_DIM * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&d_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&d_vc[l], nb));
            kv_bytes += 2 * nb;
        }
        if (dense[l].is_global && dsa_enabled) {
            int g = l / 6;
            size_t nb_ik = static_cast<size_t>(KV_HEADS) * ring * kDsaR * sizeof(__nv_fp8_e4m3);
            size_t nb_is = static_cast<size_t>(KV_HEADS) * ring * sizeof(half);
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_idx_k[g], nb_ik));
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_idx_ks[g], nb_is));
            dsa_max_blks = (global_ring / kDsaPrefixBlk) + 2;
            size_t nb_ps = static_cast<size_t>(KV_HEADS) * dsa_max_blks * HEAD_DIM * sizeof(float);
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_ksum[g], nb_ps));
            INKD_CUDA_CHECK(cudaMalloc(&d_dsa_vsum[g], nb_ps));
            kv_bytes += nb_ik + nb_is + 2 * nb_ps;
        }

        auto reg_site = [&](float*& st_ptr, float*& hist_ptr, int C) {
            st_ptr = d_conv_state_buf + state_off_f;
            hist_ptr = d_conv_hist_buf + hist_off_f;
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
        reg_site(d_conv_k[l], d_conv_k_hist[l], KV_DIM);
        reg_site(d_conv_v[l], d_conv_v_hist[l], KV_DIM);
        reg_site(d_conv_a[l], d_conv_a_hist[l], H);
        reg_site(d_conv_m[l], d_conv_m_hist[l], H);
    }
    INKD_CUDA_CHECK(cudaMalloc(&d_rewind_sites, h_sites.size() * sizeof(InkRewindSite)));
    INKD_CUDA_CHECK(cudaMemcpy(d_rewind_sites, h_sites.data(), h_sites.size() * sizeof(InkRewindSite), cudaMemcpyHostToDevice));
    fprintf(stderr, "[inkd-kv] Allocated 40 SWA (W=%d, ring=%d) + 8 Global (ring=%d, %s%s) KV cache: %.2f GiB\n",
            SWA_WIN, SWA_RING, global_ring, cfg.kv_fp8 ? "FP8" : "BF16", dsa_enabled ? "+DSA_idx" : "", kv_bytes / double(1ull << 30));

    INKD_CUDA_CHECK(cudaMalloc(&d_embed_gather, static_cast<size_t>(R) * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_iota_ids, R * sizeof(int)));
    std::vector<int> iota(R);
    for (int i = 0; i < R; ++i) iota[i] = i;
    INKD_CUDA_CHECK(cudaMemcpy(d_iota_ids, iota.data(), R * sizeof(int), cudaMemcpyHostToDevice));

    INKD_CUDA_CHECK(cudaMalloc(&d_p, static_cast<size_t>(R) * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_blocks, static_cast<size_t>(8) * R * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(R) * H * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_ar_out, static_cast<size_t>(3) * R * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_k_dyn, static_cast<size_t>(R) * 32 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_v_dyn, static_cast<size_t>(R) * 32 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_sink, static_cast<size_t>(R) * Q_HEADS * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_mlp_normed, static_cast<size_t>(R) * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_pick, static_cast<size_t>(P) * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_wts, static_cast<size_t>(P) * sizeof(float)));
    // Decode-only split-K z buffers (rows < 32; prefill rows >= 32 uses fused tf_exl3_prompt_gu/down -> saves 283 MB VRAM!)
    const size_t z_gu_elems = static_cast<size_t>(2) * 4 * 16 * kTopK * kInter;  // 9.4 MB
    const size_t z_dn_elems = static_cast<size_t>(4) * 16 * kTopK * H;         // 9.4 MB
    INKD_CUDA_CHECK(cudaMalloc(&d_ex_z, z_gu_elems * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_ex_z_down, z_dn_elems * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_taps, static_cast<size_t>(R) * 8 * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(MTP_BLOCK) * UNPADDED_VOCAB * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_top1_val, MTP_BLOCK * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_top1_id, MTP_BLOCK * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_val, 512 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_val2, 512 * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_vocab_blk_id, 512 * sizeof(int)));

    // Shared Scratch Arena v2:
    //   - Overlay A splits into A_keep (2d-persistent: gate, q_prep, rel_prep, att_out) + disjoint A_pre (2b/2c/2e) vs A_attn (2d rel_tab/part_o/part_ml)!
    //   - Overlay B shrinks d_ex_y to decode-only (2.25 MiB vs 1,152 MiB at chunk=8192!) via fused prompt_down_accum!
    auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
    dsa_m_tile = (global_ring > 262144) ? 16 : 32;
    size_t max_sub = (global_ring + 1023) / 1024;
    size_t max_fld = (global_ring + 16383) / 16384;
    max_attn_chunks = std::max<size_t>(8, std::max<size_t>(max_fld, max_sub));
    const bool use_custom_global_attn = dsa_enabled || cfg.kv_fp8;
    // When DSA or FP8 Global KV is active, prefill writes directly to d_att_out (ZERO R*48*max_fld d_part_o -> saves ~2.9 GiB @ 256K!)
    size_t part_slots = use_custom_global_attn
        ? (static_cast<size_t>(16) * Q_HEADS * std::max<size_t>(8, max_sub))
        : std::max<size_t>(static_cast<size_t>(16) * Q_HEADS * std::max<size_t>(6, max_sub),
                           static_cast<size_t>(R) * Q_HEADS * max_fld);

    const size_t sz_gate    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_qprep   = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_relprep = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attout  = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t A_keep     = sz_gate + sz_qprep + sz_relprep + sz_attout;

    const size_t sz_qkvrg   = al256(static_cast<size_t>(R) * 15104 * sizeof(uint16_t));
    const size_t sz_qraw    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(uint16_t));
    const size_t sz_kraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vraw    = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_kconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_vconv   = al256(static_cast<size_t>(R) * KV_DIM * sizeof(uint16_t));
    const size_t sz_relraw  = al256(static_cast<size_t>(R) * REL_DIM * sizeof(uint16_t));
    const size_t sz_attdns  = al256(static_cast<size_t>(R) * H * sizeof(uint16_t));
    const size_t A_pre      = sz_qkvrg + sz_qraw + sz_kraw + sz_vraw + sz_kconv + sz_vconv + sz_relraw + sz_attdns;
    const size_t A_base     = A_keep + A_pre;

    // Protect rows==1 zero-copy d_qkvrg_out (30,208 B) with a 32 KiB guard before A_sub_attn!
    const size_t sz_r1_guard = 32768ull;
    const size_t sz_reltab  = al256(static_cast<size_t>(R) * Q_HEADS * REL_EXTENT * sizeof(uint16_t));
    const size_t sz_parto   = al256(part_slots * HEAD_DIM * sizeof(float));
    const size_t sz_partml  = al256(part_slots * sizeof(float2));
    const size_t sz_dsa_iq  = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * kDsaR * sizeof(__nv_fp8_e4m3)) : 0;
    const size_t sz_dsa_iqs = dsa_enabled ? al256(static_cast<size_t>(R) * Q_HEADS * sizeof(float)) : 0;
    const size_t sz_dsa_sc  = dsa_enabled ? al256(static_cast<size_t>(dsa_m_tile) * KV_HEADS * global_ring * sizeof(uint16_t)) : 0;
    const size_t sz_dsa_tk  = dsa_enabled ? al256(static_cast<size_t>(dsa_m_tile) * KV_HEADS * cfg.dsa_topk * sizeof(int)) : 0;
    const size_t A_sub_attn = sz_reltab + sz_parto + sz_partml + sz_dsa_iq + sz_dsa_iqs + sz_dsa_sc + sz_dsa_tk;

    const bool need_deq = (cfg.dense_fmt != DenseFormat::BF16) || (cfg.enable_mtp && cfg.mtp_fmt != DenseFormat::BF16);
    const size_t sz_x_fp8    = al256(static_cast<size_t>(R) * Q_DIM * sizeof(__nv_fp8_e4m3));
    const size_t sz_x_fp8_s  = al256(static_cast<size_t>(R) * sizeof(float));
    const size_t sz_x_mxfp8s = al256(ink_mxfp8_scale_bytes(R, Q_DIM));
    const size_t sz_lt_ws    = 32ull << 20;
    const size_t sz_fp8_lt   = sz_x_fp8 + sz_x_fp8_s + sz_x_mxfp8s + sz_lt_ws;
    const size_t sz_deq = need_deq ? std::max(al256(static_cast<size_t>(15104) * H * sizeof(uint16_t)), sz_fp8_lt) : 0;

    const size_t sz_rtr   = al256(static_cast<size_t>(R) * kNumExperts * sizeof(float));
    const size_t sz_ex0   = al256(static_cast<size_t>(P) * H * sizeof(half));
    const size_t sz_ex1   = al256(static_cast<size_t>(P) * H * sizeof(half));
    const size_t sz_exd   = al256(static_cast<size_t>(P) * kInter * sizeof(half));
    const size_t sz_exy   = al256(static_cast<size_t>(256 * kTopK) * H * sizeof(float));  // deterministic <=256 rows (36 MiB!)
    const size_t sz_mlpo  = al256(static_cast<size_t>(R) * H * sizeof(float));
    const size_t B_total  = sz_rtr + sz_ex0 + sz_ex1 + sz_exd + sz_exy + sz_mlpo;

    const size_t sz_mtpf  = cfg.enable_mtp ? al256(static_cast<size_t>(6) * R * H * sizeof(uint16_t)) : 0;
    const size_t sz_mtpkv = cfg.enable_mtp ? al256(static_cast<size_t>(R) * 2 * KV_DIM * sizeof(uint16_t)) : 0;
    const size_t C_head   = sz_mtpf + sz_mtpkv;

    const size_t deq_off = std::max(A_base, C_head);
    const size_t A_total = std::max(A_keep + sz_r1_guard + A_sub_attn, deq_off + sz_deq);
    const size_t arena_bytes = std::max(A_total, B_total);
    const size_t unshared_bytes = A_base + A_sub_attn + sz_deq + B_total + C_head;
    INKD_CUDA_CHECK(cudaMalloc(&d_shared_arena, arena_bytes));
    fprintf(stderr, "[inkd-arena] Shared scratch arena v2: %.1f MiB (reclaimed %.1f MiB VRAM vs separate allocs!)\n",
            arena_bytes / double(1ull << 20), (unshared_bytes - arena_bytes) / double(1ull << 20));

    // Overlay A (Attention 2b..2e)
    {
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* p = d_shared_arena + off; off += sz; return p; };
        // A_keep (persistent across 2b..2e)
        d_gate       = static_cast<uint16_t*>(take(sz_gate));
        d_q_prep     = static_cast<uint16_t*>(take(sz_qprep));
        d_rel_prep   = static_cast<uint16_t*>(take(sz_relprep));
        d_att_out    = static_cast<uint16_t*>(take(sz_attout));
        // A_pre (live in 2b..2d-prep & 2e)
        d_qkvrg_out  = static_cast<uint16_t*>(take(sz_qkvrg));
        d_q_raw      = static_cast<uint16_t*>(take(sz_qraw));
        d_k_raw      = static_cast<uint16_t*>(take(sz_kraw));
        d_v_raw      = static_cast<uint16_t*>(take(sz_vraw));
        d_k_conv     = static_cast<uint16_t*>(take(sz_kconv));
        d_v_conv     = static_cast<uint16_t*>(take(sz_vconv));
        d_rel_raw    = static_cast<uint16_t*>(take(sz_relraw));
        d_attn_dense = static_cast<uint16_t*>(take(sz_attdns));
        // Sub-overlay A_attn (2d attention ONLY; aliases over dead A_pre past 32 KiB r1 guard!)
        size_t aoff  = A_keep + sz_r1_guard;
        d_rel_tab    = reinterpret_cast<uint16_t*>(d_shared_arena + aoff); aoff += sz_reltab;
        d_part_o     = reinterpret_cast<float*>(d_shared_arena + aoff);    aoff += sz_parto;
        d_part_ml    = reinterpret_cast<float2*>(d_shared_arena + aoff);   aoff += sz_partml;
        d_dsa_idx_q  = dsa_enabled ? reinterpret_cast<__nv_fp8_e4m3*>(d_shared_arena + aoff) : nullptr; aoff += sz_dsa_iq;
        d_dsa_idx_qs = dsa_enabled ? reinterpret_cast<float*>(d_shared_arena + aoff) : nullptr;         aoff += sz_dsa_iqs;
        d_dsa_scores = dsa_enabled ? reinterpret_cast<uint16_t*>(d_shared_arena + aoff) : nullptr;      aoff += sz_dsa_sc;
        d_dsa_topk   = dsa_enabled ? reinterpret_cast<int*>(d_shared_arena + aoff) : nullptr;
        d_dequant_tmp = need_deq ? reinterpret_cast<uint16_t*>(d_shared_arena + deq_off) : nullptr;
        d_x_fp8       = need_deq ? reinterpret_cast<__nv_fp8_e4m3*>(d_shared_arena + deq_off) : nullptr;
        d_x_fp8_s     = need_deq ? reinterpret_cast<float*>(d_shared_arena + deq_off + sz_x_fp8) : nullptr;
        d_x_mxfp8_s   = need_deq ? reinterpret_cast<uint8_t*>(d_shared_arena + deq_off + sz_x_fp8 + sz_x_fp8_s) : nullptr;
        d_lt_ws       = need_deq ? static_cast<void*>(d_shared_arena + deq_off + sz_x_fp8 + sz_x_fp8_s + sz_x_mxfp8s) : nullptr;
    }
    // Overlay B (MoE 2f..2h; starts at 0)
    {
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* p = d_shared_arena + off; off += sz; return p; };
        d_router_scores = static_cast<float*>(take(sz_rtr));
        d_ex_x0         = static_cast<half*>(take(sz_ex0));
        d_ex_x1         = static_cast<half*>(take(sz_ex1));
        d_ex_xd         = static_cast<half*>(take(sz_exd));
        d_ex_y          = static_cast<float*>(take(sz_exy));
        d_mlp_out_f32   = static_cast<float*>(take(sz_mlpo));
    }

    const size_t max_tiles = (static_cast<size_t>(R) * 6 + 63) / 64;
    max_swa_segs = 1 + (R + SWA_WIN - 1) / SWA_WIN;
    INKD_CUDA_CHECK(cudaMalloc(&d_rpos, R * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_rseg, R * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_segs, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg)));
    INKD_CUDA_CHECK(cudaMalloc(&d_tiles, max_tiles * sizeof(int2)));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_emb_pin, static_cast<size_t>(R) * H * sizeof(uint16_t), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_rpos_pin, static_cast<size_t>(R) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_rseg_pin, static_cast<size_t>(R) * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_seg_pin, static_cast<size_t>(max_swa_segs) * sizeof(InkSeg), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_tiles_pin, max_tiles * sizeof(int2), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_greedy_pin, MTP_BLOCK * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_walk_pin, MTP_BLOCK * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_mtp_margin_pin, MTP_BLOCK * sizeof(float), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaHostAlloc(&h_la_pick_pin, MTP_BLOCK * kTopK * sizeof(int), cudaHostAllocDefault));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_normed, static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t)));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_scores, static_cast<size_t>(MTP_BLOCK) * kNumExperts * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_pick, static_cast<size_t>(MTP_BLOCK) * kTopK * sizeof(int)));
    INKD_CUDA_CHECK(cudaMalloc(&d_la_wts, static_cast<size_t>(MTP_BLOCK) * kTopK * sizeof(float)));
    INKD_CUDA_CHECK(cudaMalloc(&d_one_f32, sizeof(float)));
    float one_v = 1.0f;
    INKD_CUDA_CHECK(cudaMemcpy(d_one_f32, &one_v, sizeof(float), cudaMemcpyHostToDevice));

    if (cfg.enable_mtp) {
        for (int l = 0; l < MTP_LAYERS; ++l) {
            int ring = (l == 2) ? (global_ring + MTP_BLOCK) : (SWA_WIN + MTP_BLOCK);
            size_t nb = static_cast<size_t>(ring) * KV_HEADS * HEAD_DIM * sizeof(uint16_t);
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_kc[l], nb));
            INKD_CUDA_CHECK(cudaMalloc(&d_mtp_vc[l], nb));
        }
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_newest_f, H * sizeof(uint16_t)));
        // Overlay C (MTP absorb buffers inside shared arena at offset 0 -> disjoint from forward_chunk & d_dequant_tmp!)
        d_mtp_fused  = reinterpret_cast<uint16_t*>(d_shared_arena);
        d_mtp_ctx_kv = reinterpret_cast<uint16_t*>(d_shared_arena + sz_mtpf);
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_resid, static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_x, static_cast<size_t>(MTP_BLOCK) * H * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_qkv, static_cast<size_t>(MTP_BLOCK) * (Q_DIM + 2 * KV_DIM) * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_q, static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_att, static_cast<size_t>(MTP_BLOCK) * Q_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_y, static_cast<size_t>(MTP_BLOCK) * H * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_gu, static_cast<size_t>(MTP_BLOCK) * 2 * MTP_INTER * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_act, static_cast<size_t>(MTP_BLOCK) * MTP_INTER * sizeof(uint16_t)));
        size_t mtp_chunks = (global_ring + 1023) / 1024 + 2;
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_po, mtp_chunks * MTP_BLOCK * Q_HEADS * HEAD_DIM * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_pml, mtp_chunks * MTP_BLOCK * Q_HEADS * 2 * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_rnn_ctx, 7 * 3 * MTP_RANK * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_rnn_state, MTP_RANK * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_latent, MTP_RANK * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_hidden, H * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_base, static_cast<size_t>(MTP_BLOCK) * UNPADDED_VOCAB * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_walk, MTP_BLOCK * sizeof(int)));
        INKD_CUDA_CHECK(cudaMalloc(&d_mtp_margin, MTP_BLOCK * sizeof(float)));
    }
    reset_state();
}

void InklingEngine::reset_state() {
    cur_pos = 0;
    mtp_pos = 0;
    for (int g = 0; g < 8; ++g) dsa_prefix_blks_done[g] = 0;
    INKD_CUDA_CHECK(cudaMemsetAsync(d_conv_state_buf, 0, conv_state_bytes, compute_stream));
    INKD_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
}

void InklingEngine::init(const EngineConfig& config) {
    cfg = config;
    INKD_CUDA_CHECK(cudaSetDevice(0));
    INKD_CUBLAS_CHECK(cublasCreate(&cublas));
    INKD_CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
    int least_prio = 0, high_prio = 0;
    INKD_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &high_prio));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream2, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
    INKD_CUDA_CHECK(cudaStreamCreateWithPriority(&pick_stream, cudaStreamNonBlocking, high_prio));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&pick_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&pick_d2h_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&la_d2h_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&stage_gu_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ready_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&down_done_ev, cudaEventDisableTiming));
    INKD_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_evict_ev, cudaEventDisableTiming));
    for (int w = 0; w < kMaxPrefillWaves; ++w) {
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&wave_ready_ev[w], cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&wave_aux_ev[w], cudaEventDisableTiming));
    }
    INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, compute_stream));

    load_dense_weights();
    if (cfg.enable_mtp) load_mtp_weights();
    load_dsa_weights();
    alloc_workspace();

    // Check actual free VRAM left before loading EXL3 expert cache (balanced placement shrinks stage_buf to ~2.15 GiB!)
    size_t free_b = 0, total_b = 0;
    INKD_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double free_gib = free_b / double(1ull << 30);
    double safe_vram_gib = std::min(cfg.vram_expert_gib, std::max(0.0, free_gib - 3.60));
    fprintf(stderr, "[inkd-init] Free VRAM before experts: %.2f GiB -> capping expert VRAM cache at %.2f GiB\n",
            free_gib, safe_vram_gib);
    expert_store.load(cfg.model_dir, safe_vram_gib, cfg.hot_map_path, /*stage_mib=*/256, cfg.load_threads, cfg.max_batch_rows, cfg.pinned_ram_gib);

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
    bool capture_conv_hist
) {
    if (rows <= 0 || rows > cfg.max_batch_rows) throw std::runtime_error("Invalid rows in forward_chunk");
    if (capture_conv_hist && rows > MTP_BLOCK) throw std::runtime_error("capture_conv_hist requires rows <= MTP_BLOCK");
    auto t_tot0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;

    // 1. Gather host-pinned embeddings for `rows` tokens -> true async H2D -> embed_norm (ZERO mallocs or sync stalls!)
    for (int r = 0; r < rows; ++r) {
        int tid = host_tokens[r];
        if (tid < 0 || tid >= VOCAB) throw std::runtime_error("Token ID out of range");
        std::memcpy(h_emb_pin + static_cast<size_t>(r) * H,
                    h_embed + static_cast<size_t>(tid) * H, H * sizeof(uint16_t));
        h_rpos_pin[r] = cur_pos + r;
        h_rseg_pin[r] = 0;
    }
    InkSeg* segs_h = reinterpret_cast<InkSeg*>(h_seg_pin);
    segs_h[0] = InkSeg{0, rows, cur_pos, 0, 0};
    int n_segs = 1;
    if (rows > SWA_WIN) {
        for (int m0 = 0; m0 < rows; m0 += SWA_WIN) {
            int mc = std::min(SWA_WIN, rows - m0);
            segs_h[n_segs++] = InkSeg{m0, mc, cur_pos + m0, 0, 0};
        }
    }
    int n_tiles = (rows * (Q_HEADS / KV_HEADS) + 63) / 64;
    for (int t = 0; t < n_tiles; ++t) h_tiles_pin[t] = make_int2(0, t * 64);

    INKD_CUDA_CHECK(cudaMemcpyAsync(d_embed_gather, h_emb_pin, static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_p, rows, H, 1e-6f, st);
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rpos, h_rpos_pin, static_cast<size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_rseg, h_rseg_pin, static_cast<size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_segs, h_seg_pin, static_cast<size_t>(n_segs) * sizeof(InkSeg), cudaMemcpyHostToDevice, st));
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_tiles, h_tiles_pin, static_cast<size_t>(n_tiles) * sizeof(int2), cudaMemcpyHostToDevice, st));

    const bool wide_mix = (rows > 8);
    const int P = rows * kTopK;
    const int sk_ex = (rows <= 3) ? 4 : ((rows <= 16) ? 2 : 1);

    auto tap_channel = [](int l) -> int {
        switch (l) {
            case 5: return 0; case 11: return 1; case 17: return 2; case 23: return 3;
            case 29: return 4; case 35: return 5; case 41: return 6; default: return -1;
        }
    };

    auto run_mix_fast = [&](const InkMixArgs& ma, bool wide) {
        if (ma.C == 4608 && ma.nq == 1) {
            ink_mix_fast<1><<<ma.rows, 576, 0, st>>>(ma);
        } else if (ma.C == 4608 && ma.nq == 3) {
            ink_mix_fast<3><<<ma.rows, 576, 0, st>>>(ma);
        } else {
            launch_ink2_mix(ma, wide, st);
        }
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

    // 2. Run all 48 layers
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& ly = dense[l];
        const bool do_lookahead = (cfg.lookahead_max > 0) && (rows <= MTP_BLOCK) && (l >= cfg.lookahead_min_layer) && (l >= 1);
        const int pos_hi_g = cur_pos + rows - 1;
        const int dsa_want_blk = (ly.is_global && dsa_enabled) ? std::max(0, (pos_hi_g - 32) / kDsaPrefixBlk) : 0;
        const bool dsa_need_prefix = (ly.is_global && dsa_enabled && dsa_want_blk > dsa_prefix_blks_done[l / 6]);
        const bool use_graph = cfg.enable_graphs && !cfg.profile && !do_lookahead && !dsa_dump.active && !dsa_need_prefix && (rows <= MTP_BLOCK);
        const int dyn_z_g = ly.is_global
            ? ((pos_hi_g / 1024) + 1)
            : ((pos_hi_g / 256) - (std::max(0, cur_pos - SWA_WIN + 1) / 256) + 1);

        auto run_layer_front = [&]() {
        if (capture_taps) {
            int ch = tap_channel(l);
            if (ch >= 0) {
                int tot = rows * H;
                ink_capture_tap<<<(tot + 255) / 256, 256, 0, st>>>(d_p, d_taps, rows, H, ch, 8);
            }
        }

        // 2a-la. Speculative Lookahead Router (ds41d Changes 18/21/141, 100% bit-exact!):
        // Predict layer l's RAM misses from pre-attention residual d_p BEFORE 2a..2f so copy_stream prefetches them
        // during the ~340 us of dense+sconv+attn+wo when PCIe5 would otherwise sit 100% idle!
        if (do_lookahead) {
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
            run_mix_fast(lma, false);
            launch_ink2_rowdot(d_la_normed, ly.d_router_w, d_la_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, st);
            ink_topk_fast<false><<<(rows + 7) / 8, 256, 0, st>>>(d_la_scores, ly.d_router_bias, d_la_pick, d_la_wts, rows, 8.0f);
            INKD_CUDA_CHECK(cudaEventRecord(la_ready_ev, st));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(pick_stream, la_ready_ev, 0));
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_la_pick_pin, d_la_pick, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, pick_stream));
            INKD_CUDA_CHECK(cudaEventRecord(la_d2h_ev, pick_stream));
        }

        // 2a. Pre-attention AttnRes + RMSNorm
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
        if (ly.is_global) {
            ma.nq = 3;
            ma.norm[0] = ly.d_q_norm;
            ma.norm[1] = ly.d_k_norm;
            ma.norm[2] = ly.d_v_norm;
        } else {
            ma.nq = 1;
            ma.norm[0] = ly.d_attn_norm;
        }
        ma.out = d_ar_out;
        run_mix_fast(ma, wide_mix);
        add_ms(prof.sconv_ar_ms, ts);

        const uint16_t* q_in = d_ar_out;
        const uint16_t* k_in = ly.is_global ? (d_ar_out + static_cast<size_t>(rows) * H) : d_ar_out;
        const uint16_t* v_in = ly.is_global ? (d_ar_out + static_cast<size_t>(2) * rows * H) : d_ar_out;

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
        const bool mxfp8_fast_dec = (ly.w_fused.fmt == DenseFormat::MXFP8) && (rows >= 2) && (rows <= 8);
        const bool mxfp8_fast_pf  = (ly.w_fused.fmt == DenseFormat::MXFP8) && (rows >= 128) && ((rows % 128) == 0);
        if (!ly.is_global) {
            if (fp8_fast_dec) {
                int blocks = (ly.w_fused.N + 7) / 8;
                if (rows <= 4)
                    ink_fp8_gemv_split_2r<4, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 6)
                    ink_fp8_gemv_split_2r<6, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 7)
                    ink_fp8_gemv_split_2r<7, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else
                    ink_fp8_gemv_split_2r<8, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
            } else if (mxfp8_fast_dec) {
                int blocks = (ly.w_fused.N + 7) / 8;
                if (rows <= 4)
                    ink_mxfp8_gemv_split_2r<4, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 6)
                    ink_mxfp8_gemv_split_2r<6, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 7)
                    ink_mxfp8_gemv_split_2r<7, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else
                    ink_mxfp8_gemv_split_2r<8, true><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, d_k_raw, d_v_raw, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
            } else if (mxfp8_fast_pf) {
                dim3 qg(((H >> 2) + 255) / 256, rows, 1);
                ink_quantize_mxfp8_2d<<<qg, 256, 0, st>>>(q_in, d_x_fp8, d_x_mxfp8_s, rows, H);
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
            if (fp8_fast_dec) {
                int blocks = (ly.w_fused.N + 7) / 8;
                if (rows <= 4)
                    ink_fp8_gemv_split_2r<4, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 6)
                    ink_fp8_gemv_split_2r<6, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 7)
                    ink_fp8_gemv_split_2r<7, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else
                    ink_fp8_gemv_split_2r<8, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_fp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
            } else if (mxfp8_fast_dec) {
                int blocks = (ly.w_fused.N + 7) / 8;
                if (rows <= 4)
                    ink_mxfp8_gemv_split_2r<4, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 6)
                    ink_mxfp8_gemv_split_2r<6, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else if (rows == 7)
                    ink_mxfp8_gemv_split_2r<7, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
                else
                    ink_mxfp8_gemv_split_2r<8, false><<<blocks, 128, 0, st>>>(q_in, ly.w_fused.d_fp8, ly.w_fused.d_mxfp8_s, d_q_raw, nullptr, nullptr, d_rel_raw, d_gate, rows, ly.w_fused.N, H);
            } else if (mxfp8_fast_pf) {
                dim3 qg(((H >> 2) + 255) / 256, rows, 1);
                ink_quantize_mxfp8_2d<<<qg, 256, 0, st>>>(q_in, d_x_fp8, d_x_mxfp8_s, rows, H);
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
            linear_forward(ly.wk, k_in, rows, d_k_raw, false, st);
            linear_forward(ly.wv, v_in, rows, d_v_raw, false, st);
        }
        if (rows >= 32) {
            float alpha = 1.0f, beta = 0.0f;
            INKD_CUBLAS_CHECK(cublasSetStream(cublas, st));
            INKD_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Q_HEADS, rows, H, &alpha,
                ly.d_sink_w, CUDA_R_16BF, H,
                q_in, CUDA_R_16BF, H, &beta,
                d_sink, CUDA_R_16BF, Q_HEADS,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (ly.is_global) {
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
        } else {
            launch_ink2_rowdot(q_in, ly.d_sink_w, d_sink, rows, Q_HEADS, H, 1 /*bf16*/, 0, st);
            if (ly.is_global) {
                launch_ink2_rowdot(k_in, ly.d_k_sconv_proj, d_k_dyn, rows, 32, H, 0 /*f32*/, 0, st);
                launch_ink2_rowdot(v_in, ly.d_v_sconv_proj, d_v_dyn, rows, 32, H, 0 /*f32*/, 0, st);
            }
        }
        add_ms(prof.dense_ms, td);

        // Kick off speculative lookahead PCIe5 prefetch right after 2b is queued (GPU is busy crunching 2b while
        // la_d2h_ev is already complete -> ZERO GPU bubble and full overlap across 2b_tail + 2c + 2d + 2e + 2f!)
        if (do_lookahead) {
            INKD_CUDA_CHECK(cudaEventSynchronize(la_d2h_ev));
            expert_store.start_lookahead_prefetch(l, h_la_pick_pin, P, cfg.lookahead_max, copy_stream, down_done_ev);
        }

        // 2c. K/V short convs (hoisted-weight static kernel for 40 local layers; dynamic tf_ink2_conv for 8 global layers)
        auto tc = tic();
        if (!ly.is_global) {
            dim3 gck((KV_DIM + 255) / 256, 1, (rows + 31) / 32);
            ink_conv_static_fast<true, 0><<<gck, 256, 0, st>>>(
                k_ptr, d_conv_k[l], ly.d_k_sconv_w, nullptr, nullptr, d_k_conv,
                capture_conv_hist ? d_conv_k_hist[l] : nullptr, 0, KV_DIM, rows);
            ink_conv_static_fast<true, 0><<<gck, 256, 0, st>>>(
                v_ptr, d_conv_v[l], ly.d_v_sconv_w, nullptr, nullptr, d_v_conv,
                capture_conv_hist ? d_conv_v_hist[l] : nullptr, 0, KV_DIM, rows);
        } else {
            InkConvArgs cka{};
            cka.x = k_ptr; cka.state = d_conv_k[l]; cka.w = ly.d_k_sconv_w;
            cka.dyn = d_k_dyn;
            cka.out = d_k_conv; cka.hist = capture_conv_hist ? d_conv_k_hist[l] : nullptr;
            cka.parts = 1; cka.x_bf16 = 1; cka.round_in = 0;
            cka.heads = KV_HEADS; cka.C = KV_DIM; cka.rows = rows; cka.mode = 0;
            launch_ink2_conv(cka, st);

            InkConvArgs cva = cka;
            cva.x = v_ptr; cva.state = d_conv_v[l]; cva.w = ly.d_v_sconv_w;
            cva.dyn = d_v_dyn;
            cva.out = d_v_conv; cva.hist = capture_conv_hist ? d_conv_v_hist[l] : nullptr;
            launch_ink2_conv(cva, st);
        }
        add_ms(prof.sconv_ar_ms, tc);

        // 2d. Prep + Relative bias table + Attention + Merge
        auto ta = tic();
        int ring = ly.is_global ? global_ring : SWA_RING;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        const int pos_hi = cur_pos + rows - 1;
        if (!ly.is_global) {
            const int chunk = 256;
            if (rows > SWA_WIN) {
                // Micro-tile local SWA prep + slide attention in SWA_WIN=1024 slices inside SWA_RING=2048 so prep NEVER
                // overwrites live keys needed by earlier queries in the chunk (100% causally exact for arbitrary --chunk!).
                for (int s = 0, m0 = 0; m0 < rows; ++s, m0 += SWA_WIN) {
                    const int mc = std::min(SWA_WIN, rows - m0);
                    launch_ink2_prep(
                        q_ptr + static_cast<size_t>(m0) * Q_DIM,
                        d_k_conv + static_cast<size_t>(m0) * KV_DIM,
                        d_v_conv + static_cast<size_t>(m0) * KV_DIM,
                        r_ptr + static_cast<size_t>(m0) * REL_DIM,
                        ly.d_q_scale, ly.d_rel_scale, d_rpos + m0, d_rseg + m0, reinterpret_cast<const InkSeg*>(d_segs),
                        d_q_prep + static_cast<size_t>(m0) * Q_DIM,
                        d_rel_prep + static_cast<size_t>(m0) * REL_DIM,
                        d_kc[l], d_vc[l],
                        mc, Q_HEADS, KV_HEADS, SWA_RING, 0,
                        22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
                    launch_ink2_attn_slide(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_prep, ly.d_rel_proj,
                        reinterpret_cast<const InkSeg*>(d_segs) + (1 + s), d_sink, g_ptr, d_att_out,
                        mc, Q_HEADS, KV_HEADS, SWA_RING, SWA_WIN, chunk, attn_scale, st);
                }
            } else {
                launch_ink2_prep(
                    q_ptr, d_k_conv, d_v_conv, r_ptr,
                    ly.d_q_scale, ly.d_rel_scale, d_rpos, d_rseg, reinterpret_cast<const InkSeg*>(d_segs),
                    d_q_prep, d_rel_prep, d_kc[l], d_vc[l],
                    rows, Q_HEADS, KV_HEADS, SWA_RING, 0,
                    22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
                if (rows > 16) {
                    launch_ink2_attn_slide(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_prep, ly.d_rel_proj,
                        reinterpret_cast<const InkSeg*>(d_segs), d_sink, g_ptr, d_att_out,
                        rows, Q_HEADS, KV_HEADS, SWA_RING, SWA_WIN, chunk, attn_scale, st);
                } else {
                    launch_ink2_rel_table(d_rel_prep, ly.d_rel_proj, d_rel_tab, rows * Q_HEADS, st);
                    const int tile_lo = std::max(0, cur_pos - SWA_WIN + 1);
                    const int grid_z = (pos_hi / chunk) - (tile_lo / chunk) + 1;
                    const int chunks_stride = 6;
                    launch_ink2_attn(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                        reinterpret_cast<const InkSeg*>(d_segs), d_tiles, d_part_o, d_part_ml,
                        n_tiles, grid_z, Q_HEADS, KV_HEADS, SWA_RING, SWA_WIN, chunk, 0, chunks_stride,
                        attn_scale, 0, false, st);
                    launch_ink2_merge(
                        d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_att_out,
                        rows, Q_HEADS, SWA_WIN, chunk, 0, chunks_stride, 1, st);
                }
            }
        } else {
            if (cfg.kv_fp8) {
                int g = l / 6;
                dim3 gprep(rows, Q_HEADS + 2 * KV_HEADS, 1);
                ink_prep_global_fp8<<<gprep, 32, 0, st>>>(
                    q_ptr, d_k_conv, d_v_conv, r_ptr,
                    ly.d_q_scale, ly.d_rel_scale, d_rpos,
                    d_q_prep, d_rel_prep,
                    d_kc_fp8[g], d_kc_sf[g], d_vc_fp8[g], d_vc_sf[g],
                    Q_HEADS, KV_HEADS, ring,
                    22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f);
            } else {
                launch_ink2_prep(
                    q_ptr, d_k_conv, d_v_conv, r_ptr,
                    ly.d_q_scale, ly.d_rel_scale, d_rpos, d_rseg, reinterpret_cast<const InkSeg*>(d_segs),
                    d_q_prep, d_rel_prep, d_kc[l], d_vc[l],
                    rows, Q_HEADS, KV_HEADS, ring, 1,
                    22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
            }
            if (dsa_enabled) {
                int g = l / 6;
                dim3 gpk(rows, KV_HEADS, 1);
                if (cfg.kv_fp8) {
                    ink_dsa_project_k<true><<<gpk, 32, 0, st>>>(
                        d_kc_fp8[g], d_kc_sf[g], d_dsa_wk[g], d_rpos, d_dsa_idx_k[g], d_dsa_idx_ks[g], ring);
                } else {
                    ink_dsa_project_k<false><<<gpk, 32, 0, st>>>(
                        d_kc[l], nullptr, d_dsa_wk[g], d_rpos, d_dsa_idx_k[g], d_dsa_idx_ks[g], ring);
                }
            }

            if (dsa_dump.active) {
                int g = l / 6;
                std::vector<int> sel_rows;
                sel_rows.reserve(rows);
                for (int r = 0; r < rows; ++r) {
                    int pos = cur_pos + r;
                    if (pos >= dsa_dump.q_min_pos &&
                        (((pos - dsa_dump.q_min_pos) % dsa_dump.q_stride == 0) ||
                         (pos >= dsa_dump.total_len - dsa_dump.q_tail))) {
                        sel_rows.push_back(r);
                        if (g == 0) dsa_dump.q_pos_recorded.push_back(pos);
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
                        snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d.bf16", dsa_dump.out_dir.c_str(), tag, g);
                        FILE* fp = fopen(pbuf, "ab");
                        if (!fp) throw std::runtime_error(std::string("Failed to open ") + pbuf);
                        fwrite(h_sel.data(), sizeof(uint16_t), h_sel.size(), fp);
                        fclose(fp);
                    };
                    dump_rows(d_q_prep, Q_DIM, "q_prep");
                    dump_rows(d_rel_prep, REL_DIM, "rel_prep");
                    dump_rows(d_sink, Q_HEADS, "sink");
                    if (dsa_dump.dump_qin) dump_rows(q_in, H, "q_in");
                }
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
                launch_ink2_rel_table(d_rel_prep, ly.d_rel_proj, d_rel_tab, rows * Q_HEADS, st);
            }
            if (!dsa_enabled && !cfg.kv_fp8) {
                const int chunk = 16384;
                if (rows <= 16) {
                    const int subs = 16;  // 16384 / 1024
                    const int n_sub = (pos_hi / 1024) + 1;
                    launch_ink2_attn(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                        reinterpret_cast<const InkSeg*>(d_segs), d_tiles, d_part_o, d_part_ml,
                        n_tiles, n_sub, Q_HEADS, KV_HEADS, ring, 0, chunk, 0, n_sub,
                        attn_scale, 1 /*split*/, false, st);
                    launch_ink2_merge(
                        d_part_o, d_part_ml, d_sink, g_ptr, d_rpos, d_att_out,
                        rows, Q_HEADS, 0, chunk, 0, n_sub, subs, st);
                } else {
                    const int n_chk = (pos_hi / chunk) + 1;
                    // Fused 128-pair 3-stage cp.async + ldmatrix4 global prompt attention!
                    launch_ink2_attn_prompt(
                        d_q_prep, d_kc[l], d_vc[l], d_rel_tab,
                        reinterpret_cast<const InkSeg*>(d_segs), d_part_o, d_part_ml,
                        rows, n_chk, Q_HEADS, KV_HEADS, ring, chunk, 0, n_chk, attn_scale, st);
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
                    if (dsa_want_blk > dsa_prefix_blks_done[g]) {
                        int b_lo = dsa_prefix_blks_done[g] + 1;
                        if (cfg.kv_fp8) {
                            ink_dsa_update_kv_prefix<true><<<KV_HEADS, 128, 0, st>>>(
                                kc_p, ks_p, vc_p, vs_p, d_dsa_ksum[g], d_dsa_vsum[g], ring, dsa_max_blks, b_lo, dsa_want_blk);
                        } else {
                            ink_dsa_update_kv_prefix<false><<<KV_HEADS, 128, 0, st>>>(
                                kc_p, ks_p, vc_p, vs_p, d_dsa_ksum[g], d_dsa_vsum[g], ring, dsa_max_blks, b_lo, dsa_want_blk);
                        }
                        dsa_prefix_blks_done[g] = dsa_want_blk;
                    }
                    dim3 gpq(rows, Q_HEADS, 1);
                    ink_dsa_project_q<<<gpq, 32, 0, st>>>(d_q_prep, d_dsa_wq[g], d_dsa_alpha[g], d_dsa_idx_q, d_dsa_idx_qs);
                }
                if (rows <= 16) {
                    // Decode (100% CUDA-Graph Safe via bucket_pos_hi matching dyn_z_g!)
                    const bool need_dsa = dsa_enabled && (pos_hi >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
                    if (need_dsa) {
                        const int bucket_pos_hi = ((pos_hi / 1024) + 1) * 1024 - 1;
                        const int max_far_hi = std::min(global_ring - 1, bucket_pos_hi) - kDsaWLocal;
                        const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                        const int k_blk = 2048;
                        const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                        dim3 gsc(n_kblk, KV_HEADS, (rows + 7) / 8);
                        ink_dsa_score_fp8_tc<<<gsc, 128, 0, st>>>(
                            d_dsa_idx_q, d_dsa_idx_qs, d_dsa_idx_k[g], d_dsa_idx_ks[g],
                            d_dsa_qb[g], d_rpos, d_dsa_scores,
                            0, rows, ring, k_blk, max_far_hi, ring);
                        dim3 gtk(rows, KV_HEADS, 1);
                        ink_dsa_topk_hist<<<gtk, 256, 0, st>>>(d_dsa_scores, d_rpos, d_dsa_topk, 0, ring, cfg.dsa_topk);
                    }
                    const int n_splits = 8;
                    dim3 gatt(rows, KV_HEADS, n_splits);
                    if (cfg.kv_fp8) {
                        ink_dsa_attn_decode_split<true><<<gatt, 192, 0, st>>>(
                            d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_rpos, d_dsa_topk,
                            d_part_o, d_part_ml, ring, cfg.dsa_topk, dsa_enabled ? 1 : 0, n_splits, attn_scale);
                    } else {
                        ink_dsa_attn_decode_split<false><<<gatt, 192, 0, st>>>(
                            d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_rpos, d_dsa_topk,
                            d_part_o, d_part_ml, ring, cfg.dsa_topk, dsa_enabled ? 1 : 0, n_splits, attn_scale);
                    }
                    ink_dsa_merge_splits<<<rows * Q_HEADS, 128, 0, st>>>(
                        d_part_o, d_part_ml, d_q_prep, dsa_enabled ? d_dsa_ksum[g] : nullptr, dsa_enabled ? d_dsa_vsum[g] : nullptr,
                        d_sink, g_ptr, d_rpos, d_att_out, n_splits, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, attn_scale, cfg.dsa_virt_c);
                } else {
                    // Prefill micro-tiled over dsa_m_tile + Native Tensor Core m16n8k16 Sparse Attention!
                    for (int m0 = 0; m0 < rows; m0 += dsa_m_tile) {
                        const int mc = std::min(dsa_m_tile, rows - m0);
                        const int tile_pos_hi = cur_pos + m0 + mc - 1;
                        const bool need_dsa = dsa_enabled && (tile_pos_hi >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
                        if (need_dsa) {
                            const int max_far_hi = tile_pos_hi - kDsaWLocal;
                            const int n_far_max = std::max(1, max_far_hi - kDsaWSink + 1);
                            const int k_blk = 2048;
                            const int n_kblk = (n_far_max + k_blk - 1) / k_blk;
                            dim3 gsc(n_kblk, KV_HEADS, (mc + 7) / 8);
                            ink_dsa_score_fp8_tc<<<gsc, 128, 0, st>>>(
                                d_dsa_idx_q, d_dsa_idx_qs, d_dsa_idx_k[g], d_dsa_idx_ks[g],
                                d_dsa_qb[g], d_rpos, d_dsa_scores,
                                m0, mc, ring, k_blk, max_far_hi, ring);
                            dim3 gtk(mc, KV_HEADS, 1);
                            ink_dsa_topk_hist<<<gtk, 256, 0, st>>>(d_dsa_scores, d_rpos, d_dsa_topk, m0, ring, cfg.dsa_topk);
                        }
                        dim3 gatt(mc, KV_HEADS, 1);
                        if (cfg.kv_fp8) {
                            ink_dsa_attn_prefill_tc<true><<<gatt, 128, 0, st>>>(
                                d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                dsa_enabled ? d_dsa_ksum[g] : nullptr, dsa_enabled ? d_dsa_vsum[g] : nullptr,
                                d_att_out, m0, ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, attn_scale, cfg.dsa_virt_c);
                        } else {
                            ink_dsa_attn_prefill_tc<false><<<gatt, 128, 0, st>>>(
                                d_q_prep, kc_p, ks_p, vc_p, vs_p, d_rel_tab, d_sink, g_ptr, d_rpos, d_dsa_topk,
                                dsa_enabled ? d_dsa_ksum[g] : nullptr, dsa_enabled ? d_dsa_vsum[g] : nullptr,
                                d_att_out, m0, ring, dsa_max_blks, cfg.dsa_topk, dsa_enabled ? 1 : 0, attn_scale, cfg.dsa_virt_c);
                        }
                    }
                }
            }
        }
        add_ms(prof.attn_ms, ta);

        // 2e. Output proj + attn_sconv + AttnRes boundary update
        auto td2 = tic();
        linear_forward(ly.wo, d_att_out, rows, d_attn_dense, false, st);
        add_ms(prof.dense_ms, td2);

        auto tc2 = tic();
        // Fused hoisted-weight attn_sconv + AttnRes partial update (mode=1, 100% bit-identical to tf_ink2_conv!)
        if (ly.is_boundary) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(
                d_blocks + static_cast<size_t>(ly.blocks_in) * cfg.max_batch_rows * H,
                d_p, static_cast<size_t>(rows) * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
        }
        {
            dim3 gca((H + 255) / 256, 1, (rows + 31) / 32);
            ink_conv_static_fast<true, 1><<<gca, 256, 0, st>>>(
                d_attn_dense, d_conv_a[l], ly.d_attn_sconv_w,
                ly.is_boundary ? nullptr : d_p, d_partial, nullptr,
                capture_conv_hist ? d_conv_a_hist[l] : nullptr, 0, H, rows);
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

        // 2f. MoE Router (Top-8): cuBLAS TC GEMM + fused 1-warp sigmoid/topk for prefill; rowdot + 1-warp topk for decode!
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
            ink_topk_fast<true><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, 8.0f);
        } else {
            launch_ink2_rowdot(d_mlp_normed, ly.d_router_w, d_router_scores, rows, kNumExperts, H, 0 /*f32*/, 1 /*sigmoid*/, st);
            ink_topk_fast<false><<<(rows + 7) / 8, 256, 0, st>>>(d_router_scores, ly.d_router_bias, d_pick, d_wts, rows, 8.0f);
        }
        add_ms(prof.router_ms, tr);
        }; // end run_layer_front

        if (use_graph) {
            const bool is_dsa_active = ly.is_global && dsa_enabled && (pos_hi_g >= kDsaWSink + kDsaWLocal + cfg.dsa_topk);
            uint64_t gkey = (static_cast<uint64_t>(l) << 32) |
                            (static_cast<uint64_t>(rows) << 24) |
                            (static_cast<uint64_t>(capture_conv_hist ? 1 : 0) << 23) |
                            (static_cast<uint64_t>(capture_taps ? 1 : 0) << 22) |
                            (static_cast<uint64_t>(is_dsa_active ? 1 : 0) << 21) |
                            static_cast<uint64_t>(dyn_z_g & 0xFFFF);
            auto git = layer_graph_cache.find(gkey);
            if (git == layer_graph_cache.end()) {
                if (layer_graph_cache.size() >= 1024) {
                    for (auto& kv : layer_graph_cache) if (kv.second) cudaGraphExecDestroy(kv.second);
                    layer_graph_cache.clear();
                }
                cudaGraph_t gr = nullptr;
                INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                run_layer_front();
                INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                cudaGraphExec_t exec = nullptr;
                INKD_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                INKD_CUDA_CHECK(cudaGraphDestroy(gr));
                git = layer_graph_cache.emplace(gkey, exec).first;
            }
            INKD_CUDA_CHECK(cudaGraphLaunch(git->second, st));
        } else {
            run_layer_front();
        }

        // 2g+2h. Zero-bubble rot_in overlap + Prefill 4-wave dual-DMA pipelining + Decode two-part Split Upload!
        auto tst = tic();
        auto& le = expert_store.layers[l];
        const bool use_prompt_moe = (rows >= 32);
        // Record pick_ready_ev IMMEDIATELY after topk & launch fused rot_in right away so GPU works while CPU sorts d_pick!
        INKD_CUDA_CHECK(cudaEventRecord(pick_ready_ev, st));
        launch_exl3_rot_in(d_mlp_normed, H, d_pick, le.d_suh_g, le.d_suh_u, d_ex_x0, d_ex_x1, P, H, kTopK, kNumExperts, st);

        int n_vram = 0, n_ram = 0, n_vram_pairs = 0, n_ram_pairs = 0, max_bucket = 1, n_waves = 0;
        PrefillWave waves[kMaxPrefillWaves];
        expert_store.stage_layer_experts(
            l, d_pick, P, st, copy_stream, copy_stream2, d2h_stream, pick_stream,
            pick_ready_ev, pick_d2h_ev, down_done_ev, stage_gu_ready_ev, stage_ready_ev, d2h_evict_ev,
            wave_ready_ev, wave_aux_ev,
            cfg.enable_dyn_cache, use_prompt_moe, use_prompt_moe ? 64 : 16,
            n_vram, n_ram, n_vram_pairs, n_ram_pairs, max_bucket, waves, n_waves);

        if (use_prompt_moe) {
            // Deterministic d_ex_y for <=256 rows (bit-exact short prompt & parity!); fused atomicAdd down_accum for >256 rows (eliminates 1.1-2.2 GiB d_ex_y + 110 GB DRAM!)
            const bool use_down_accum = (rows > 256);
            if (use_down_accum) {
                INKD_CUDA_CHECK(cudaMemsetAsync(d_mlp_out_f32, 0, static_cast<size_t>(rows) * H * sizeof(float), st));
            }
            if (n_vram > 0) {
                if (!cfg.overlap_experts && n_waves > 0) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[n_waves - 1], 0));
                }
                // Run ALL VRAM prefill MoE concurrently while Wave 0 DMAs over PCIe5!
                launch_exl3_prompt_gu(
                    le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u,
                    expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd, H, kInter, n_vram, le.d_k2_g, st);
                if (use_down_accum) {
                    launch_exl3_prompt_down_accum(
                        le.bits_d, d_ex_xd, le.d_tp_vram_d,
                        expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members,
                        le.d_svh_d, d_wts, d_mlp_out_f32, kInter, H, kTopK, n_vram, le.d_k2_d, st);
                } else {
                    launch_exl3_prompt_down(
                        le.bits_d, d_ex_xd, le.d_tp_vram_d,
                        expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members,
                        le.d_svh_d, d_ex_y, kInter, H, n_vram, le.d_k2_d, st);
                }
            }
            if (n_waves > 0) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[0], 0));
            }
            add_ms(prof.expert_stage_ms, tst);

            auto te = tic();
            for (int w = 0; w < n_waves; ++w) {
                if (w > 0) {
                    INKD_CUDA_CHECK(cudaStreamWaitEvent(st, wave_ready_ev[w], 0));
                }
                const int off = waves[w].item_off;
                const int cnt = waves[w].item_cnt;
                launch_exl3_prompt_gu(
                    le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u,
                    expert_store.d_items + 3 * off, expert_store.d_counts + 3 + w, expert_store.d_std_members,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd, H, kInter, cnt, le.d_k2_g, st);
                if (use_down_accum) {
                    launch_exl3_prompt_down_accum(
                        le.bits_d, d_ex_xd, le.d_tp_d,
                        expert_store.d_items + 3 * off, expert_store.d_counts + 3 + w, expert_store.d_std_members,
                        le.d_svh_d, d_wts, d_mlp_out_f32, kInter, H, kTopK, cnt, le.d_k2_d, st);
                } else {
                    launch_exl3_prompt_down(
                        le.bits_d, d_ex_xd, le.d_tp_d,
                        expert_store.d_items + 3 * off, expert_store.d_counts + 3 + w, expert_store.d_std_members,
                        le.d_svh_d, d_ex_y, kInter, H, cnt, le.d_k2_d, st);
                }
            }
            if (n_ram > 0) {
                expert_store.finish_layer_promotions(l, st, d2h_evict_ev);
                INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
            }
            if (!use_down_accum) {
                dim3 gws(((H / 4) + 255) / 256, rows, 1);
                ink_weighted_sum_f32<<<gws, 256, 0, st>>>(d_ex_y, d_wts, d_mlp_out_f32, rows, H, kTopK);
            }
            add_ms(prof.expert_compute_ms, te);
        } else {
            if (!cfg.overlap_experts && n_ram > 0) {
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_ready_ev, 0));
            }
            if (n_vram > 0) {
                // Run ALL VRAM decode MoE (gu + capped SwiGLU + down) via fast 0-smem NT=4 OCC2 grouped_mcg!
                // Uses sk_ex=2 on MTP verify (rows>=4) to cut d_ex_z/d_ex_z_down DRAM traffic in HALF while saturating 188 SMs!
                launch_exl3_grouped_mcg(
                    le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_vram_g, le.d_tp_vram_u, le.d_k2_g, le.d_k2_u,
                    expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z,
                    H, kInter, P, sk_ex, max_bucket, kTopK, n_vram, 2, /*standard=*/1, st);
                launch_exl3_gateup_capped_subset(
                    d_ex_z, d_pick, expert_store.d_std_members, n_vram_pairs,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd,
                    P, kInter, sk_ex, kNumExperts, 4.0f, 25.0f, st);
                launch_exl3_grouped_mcg(
                    le.bits_d, d_ex_xd, d_ex_xd, le.d_tp_vram_d, le.d_tp_vram_d, le.d_k2_d, le.d_k2_d,
                    expert_store.d_items, expert_store.d_counts + 0, expert_store.d_std_members, d_ex_z_down,
                    kInter, H, P, sk_ex, max_bucket, kTopK, n_vram, 1, /*standard=*/1, st);
            }
            // Now that compute_stream is ALREADY crunching n_vram EXL3, run CPU SLRU victim scan + queue d2h_stream!
            expert_store.start_layer_evictions(l, d2h_stream, d2h_evict_ev);
            if (n_ram > 0) {
                // ds41d Change 142 Split Upload: start RAM gate+up + capped SwiGLU as soon as gate+up lands (while down is still DMAing!)
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_gu_ready_ev, 0));
            }
            add_ms(prof.expert_stage_ms, tst);

            auto te = tic();
            if (n_ram > 0) {
                launch_exl3_grouped_mcg(
                    le.bits_g, d_ex_x0, d_ex_x1, le.d_tp_g, le.d_tp_u, le.d_k2_g, le.d_k2_u,
                    expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z,
                    H, kInter, P, sk_ex, max_bucket, kTopK, n_ram, 2, /*standard=*/1, st);
                launch_exl3_gateup_capped_subset(
                    d_ex_z, d_pick, expert_store.d_std_members + n_vram_pairs, n_ram_pairs,
                    le.d_svh_g, le.d_svh_u, le.d_suh_d, d_ex_xd,
                    P, kInter, sk_ex, kNumExperts, 4.0f, 25.0f, st);
                INKD_CUDA_CHECK(cudaStreamWaitEvent(st, stage_ready_ev, 0));
                launch_exl3_grouped_mcg(
                    le.bits_d, d_ex_xd, d_ex_xd, le.d_tp_d, le.d_tp_d, le.d_k2_d, le.d_k2_d,
                    expert_store.d_items + 3 * n_vram, expert_store.d_counts + 1, expert_store.d_std_members, d_ex_z_down,
                    kInter, H, P, sk_ex, max_bucket, kTopK, n_ram, 1, /*standard=*/1, st);
                expert_store.finish_layer_promotions(l, st, d2h_evict_ev);
                INKD_CUDA_CHECK(cudaEventRecord(down_done_ev, st));
            }
            launch_exl3_down_combine(
                d_ex_z_down, d_pick, le.d_svh_d, d_ex_y, d_wts, d_mlp_out_f32,
                rows, H, sk_ex, kNumExperts, kTopK, st);
            add_ms(prof.expert_compute_ms, te);
        }

        // 2i. Fused hoisted-weight Post-MLP conv + residual into d_p (mode=2, 100% bit-identical to tf_ink2_conv!)
        auto tc3 = tic();
        {
            dim3 gcm((H + 255) / 256, 1, (rows + 31) / 32);
            ink_conv_static_fast<false, 2><<<gcm, 256, 0, st>>>(
                d_mlp_out_f32, d_conv_m[l], ly.d_mlp_sconv_w,
                nullptr, d_partial, d_p,
                capture_conv_hist ? d_conv_m_hist[l] : nullptr, 1, H, rows);
        }
        add_ms(prof.sconv_ar_ms, tc3);
    }

    // 3. Final Output AttnRes + RMSNorm + Unembed + Top-1 (CUDA-Graphed on decode; softcap skipped when !out_logits_last!)
    auto tu = tic();
    const int work_rows = (all_logits || capture_taps) ? rows : 1;
    const int first_row = (work_rows == rows) ? 0 : (rows - 1);
    const int logit_rows = all_logits ? rows : 1;
    const int logit_off = (!all_logits && capture_taps) ? (rows - 1) : 0;

    auto run_final = [&]() {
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
        run_mix_fast(fma, work_rows > 8);

        if (capture_taps) {
            int tot = rows * H;
            ink_capture_tap<<<(tot + 255) / 256, 256, 0, st>>>(d_mlp_normed, d_taps, rows, H, 7, 8);
        }

        LinearWeight unembed_view = unembed;
        unembed_view.N = UNPADDED_VOCAB;
        linear_forward(unembed_view, d_mlp_normed + static_cast<size_t>(logit_off) * H, logit_rows, d_logits, true /*f32*/, st);
        if (out_logits_last) {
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
    };

    const bool use_final_graph = cfg.enable_graphs && !cfg.profile && !out_logits_last && (rows <= MTP_BLOCK);
    if (use_final_graph) {
        uint64_t fkey = (static_cast<uint64_t>(rows) << 4) | (all_logits ? 2u : 0u) | (capture_taps ? 1u : 0u);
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

    out_greedy.resize(logit_rows);
    if (out_logits_last) {
        INKD_CUDA_CHECK(cudaMemcpyAsync(
            out_logits_last,
            d_logits + static_cast<size_t>(logit_rows - 1) * UNPADDED_VOCAB,
            UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    std::memcpy(out_greedy.data(), h_greedy_pin, logit_rows * sizeof(int));
    add_ms(prof.unembed_ms, tu);

    cur_pos += rows;
    prof.total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tot0).count();
    prof.calls++;
}

int InklingEngine::prefill(const std::vector<int>& prompt_tokens, float* out_logits_last) {
    reset_state();
    int n = static_cast<int>(prompt_tokens.size());
    int next_tok = 0;
    std::vector<int> gr;
    for (int i = 0; i < n; i += cfg.max_batch_rows) {
        int chunk = std::min(cfg.max_batch_rows, n - i);
        bool is_last = (i + chunk == n);
        int start_p = cur_pos;
        forward_chunk(prompt_tokens.data() + i, chunk, false, cfg.enable_mtp, gr, is_last ? out_logits_last : nullptr);
        if (cfg.enable_mtp) {
            mtp_absorb(start_p, chunk);
        }
        next_tok = gr[0];
    }
    return next_tok;
}

void InklingEngine::prefill_and_dump_dsa(const std::vector<int>& prompt_tokens, const std::string& doc_dir,
                                          int q_min_pos, int q_stride, int q_tail, bool dump_qin, bool dump_v) {
    int L = static_cast<int>(prompt_tokens.size());
    if (L > global_ring) throw std::runtime_error("DSA dump prompt length exceeds global_ring");
    mkdir(doc_dir.c_str(), 0755);
    // Clean previous partial files for this doc_dir
    for (int g = 0; g < 8; ++g) {
        char pbuf[512];
        for (const char* tag : {"q_prep", "rel_prep", "sink", "q_in"}) {
            snprintf(pbuf, sizeof(pbuf), "%s/%s_g%d.bf16", doc_dir.c_str(), tag, g);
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

int InklingEngine::decode_step(int token_id, float* out_logits) {
    std::vector<int> gr;
    int start_p = cur_pos;
    forward_chunk(&token_id, 1, false, cfg.enable_mtp, gr, out_logits);
    if (cfg.enable_mtp) mtp_absorb(start_p, 1);
    return gr[0];
}

void InklingEngine::mtp_absorb(int start_pos, int rows) {
    if (!mtp.loaded || rows <= 0) return;
    auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;

    // Fuse 8 captured taps -> 6 fused channels (layers 0..4 + markov head 5)
    for (int f = 0; f < 6; ++f) {
        const uint16_t* norm_w = (f < 5) ? mtp.layers[f].d_dflare_norm : mtp.d_markov_dflare;
        launch_dsp_mix(d_taps, mtp.d_fuse_alpha + f * 8, norm_w,
                       d_mtp_fused + static_cast<size_t>(f) * rows * H, rows, 8, H, 1e-6f, st);
    }
    // Save newest f_rnn (last row of channel 5)
    INKD_CUDA_CHECK(cudaMemcpyAsync(
        d_mtp_newest_f,
        d_mtp_fused + (static_cast<size_t>(5) * rows + (rows - 1)) * H,
        H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));

    // Project fused ctx KV directly into d_mtp_ctx_kv (1 GEMV/layer, zero pack kernel!)
    // For the 4 SWA MTP layers (ring = SWA_WIN + MTP_BLOCK), only the trailing min(rows, SWA_WIN) tokens
    // can ever be read, so skipping earlier rows both eliminates concurrent ring-slot races AND speeds up prefill!
    for (int l = 0; l < MTP_LAYERS; ++l) {
        const auto& ml = mtp.layers[l];
        const int skip = ml.is_global ? 0 : std::max(0, rows - SWA_WIN);
        const int n_abs = rows - skip;
        const uint16_t* fin = d_mtp_fused + (static_cast<size_t>(l) * rows + skip) * H;
        linear_forward(ml.ctx_kv_proj, fin, n_abs, d_mtp_ctx_kv, false, st);
        int ring = ml.is_global ? (global_ring + MTP_BLOCK) : (SWA_WIN + MTP_BLOCK);
        launch_dsp_qk(d_mtp_ctx_kv, nullptr, ml.d_k_norm_ctx, nullptr, d_mtp_kc[l], d_mtp_vc[l],
                      2 * KV_DIM, n_abs, 0, KV_HEADS, ring, start_pos + skip, 1e-6f, 1e6f, st);
    }
    mtp_pos = start_pos + rows;
    if (cfg.profile) {
        cudaStreamSynchronize(st);
        prof.mtp_absorb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void InklingEngine::mtp_draft(int anchor_token, int depth, std::vector<int>& drafted_tokens) {
    auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = compute_stream;
    const int T = MTP_BLOCK; // 8
    depth = std::min(depth, T - 1);

    // Row 0 = embed_norm(anchor_token), Rows 1..7 = mask_embed (1 fused broadcast launch instead of 7 cudaMemcpyAsync!)
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_embed_gather, h_embed + static_cast<size_t>(anchor_token) * H, H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    launch_ink2_embed(d_iota_ids, d_embed_gather, d_embed_norm, d_mtp_resid, 1, H, 1e-6f, st);
    {
        dim3 gm(((H / 8) + 255) / 256, T - 1, 1);
        ink_broadcast_mask_embed<<<gm, 256, 0, st>>>(mtp.d_mask_embed, d_mtp_resid, T, H);
    }

    // Initial input layernorm for layer 0
    launch_dsp_addnorm(d_mtp_resid, nullptr, 0, T * H, mtp.layers[0].d_input_norm, d_mtp_x, T, H, 1e-6f, st);

    const int pos0 = mtp_pos; // anchor position
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    for (int l = 0; l < MTP_LAYERS; ++l) {
        const auto& ml = mtp.layers[l];
        int ring = ml.is_global ? (global_ring + MTP_BLOCK) : (SWA_WIN + MTP_BLOCK);
        // Fused QKV directly into d_mtp_qkv (1 GEMV instead of 3 + pack!)
        linear_forward(ml.qkv_proj, d_mtp_x, T, d_mtp_qkv, false, st);

        launch_dsp_qk(d_mtp_qkv, ml.d_q_norm, ml.d_k_norm, d_mtp_q, d_mtp_kc[l], d_mtp_vc[l],
                      Q_DIM + 2 * KV_DIM, T, Q_HEADS, KV_HEADS, ring, pos0, 1e-6f, 1e6f, st);

        int hi = pos0 + T - 1;
        int lo = ml.is_global ? 0 : std::max(0, hi - SWA_WIN + 1);
        launch_dsp_attn(d_mtp_q, d_mtp_kc[l], d_mtp_vc[l], d_mtp_po, d_mtp_pml, d_mtp_att,
                        T, Q_HEADS, KV_HEADS, ring, lo, hi, scale, st);

        linear_forward(ml.o_proj, d_mtp_att, T, d_mtp_y, true /*f32*/, st);
        launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, ml.d_post_norm, d_mtp_x, T, H, 1e-6f, st);

        // Fused gate+up directly into d_mtp_gu -> vectorized uint4 packed SwiGLU!
        linear_forward(ml.gu_proj, d_mtp_x, T, d_mtp_gu, false, st);
        dim3 gsw(((MTP_INTER / 8) + 255) / 256, T, 1);
        ink_swiglu_packed_bf16<<<gsw, 256, 0, st>>>(d_mtp_gu, d_mtp_act, T, MTP_INTER);
        linear_forward(ml.down_proj, d_mtp_act, T, d_mtp_y, true /*f32*/, st);

        const uint16_t* next_norm = (l + 1 < MTP_LAYERS) ? mtp.layers[l + 1].d_input_norm : mtp.d_norm;
        launch_dsp_addnorm(d_mtp_resid, d_mtp_y, 1, T * H, next_norm, d_mtp_x, T, H, 1e-6f, st);
    }

    // Markov head recurrence for `depth` draft tokens: FP8 folded phi + fused multi-SM top1 + CUDA Graph!
    h_mtp_walk_pin[0] = anchor_token;
    for (int i = 1; i < 8; ++i) h_mtp_walk_pin[i] = 0;
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_mtp_walk, h_mtp_walk_pin, 8 * sizeof(int), cudaMemcpyHostToDevice, st));

    auto run_markov = [&]() {
        ink_dsp_ctx_fast<<<(3 * MTP_RANK + 7) / 8, 256, 0, st>>>(
            d_mtp_x + H, d_mtp_newest_f, mtp.d_rnn_proj_w, mtp.d_rnn_proj_b, d_mtp_rnn_ctx, depth, H, MTP_RANK);
        INKD_CUDA_CHECK(cudaMemsetAsync(d_mtp_rnn_state, 0, MTP_RANK * sizeof(uint16_t), st));
        LinearWeight unembed_view = unembed;
        unembed_view.N = UNPADDED_VOCAB;
        linear_forward(unembed_view, d_mtp_x + H, depth, d_mtp_base, /*out_f32=*/false, st);
        for (int s = 0; s < depth; ++s) {
            launch_dsp_rnn(d_mtp_rnn_ctx + static_cast<size_t>(s) * 3 * MTP_RANK,
                           mtp.d_rnn_proj_w, mtp.d_markov_w1, d_mtp_walk, s,
                           d_mtp_rnn_state, d_mtp_latent, MTP_RANK, H, st);
            if (mtp.d_fold_fp8) {
                ink_dsp_vocab_fp8_top1_p1<<<512, 256, 0, st>>>(
                    d_mtp_base + static_cast<size_t>(s) * UNPADDED_VOCAB,
                    d_mtp_latent, mtp.d_fold_fp8, mtp.d_fold_s, mtp.d_fbias,
                    UNPADDED_VOCAB, d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id);
            } else {
                ink_dsp_vocab_bf16_top1_p1<<<512, 256, 0, st>>>(
                    d_mtp_base + static_cast<size_t>(s) * UNPADDED_VOCAB,
                    d_mtp_latent, mtp.d_fold, mtp.d_fbias,
                    UNPADDED_VOCAB, d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id);
            }
            ink_dsp_vocab_top1_p2<<<1, 512, 0, st>>>(
                d_vocab_blk_val, d_vocab_blk_val2, d_vocab_blk_id, 512, d_mtp_walk + s + 1, d_mtp_margin + s);
        }
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_mtp_walk_pin + 1, d_mtp_walk + 1, depth * sizeof(int), cudaMemcpyDeviceToHost, st));
        INKD_CUDA_CHECK(cudaMemcpyAsync(h_mtp_margin_pin, d_mtp_margin, depth * sizeof(float), cudaMemcpyDeviceToHost, st));
    };

    if (cfg.enable_graphs && !cfg.profile) {
        auto mit = mtp_markov_graph_cache.find(depth);
        if (mit == mtp_markov_graph_cache.end()) {
            cudaGraph_t gr = nullptr;
            INKD_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            run_markov();
            INKD_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            cudaGraphExec_t exec = nullptr;
            INKD_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            INKD_CUDA_CHECK(cudaGraphDestroy(gr));
            mit = mtp_markov_graph_cache.emplace(depth, exec).first;
        }
        INKD_CUDA_CHECK(cudaGraphLaunch(mit->second, st));
    } else {
        run_markov();
    }

    drafted_tokens.resize(depth);
    INKD_CUDA_CHECK(cudaStreamSynchronize(st));
    std::memcpy(drafted_tokens.data(), h_mtp_walk_pin + 1, depth * sizeof(int));
    if (cfg.profile) {
        prof.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void InklingEngine::backup_conv_states() {
    INKD_CUDA_CHECK(cudaMemcpyAsync(d_conv_bak_buf, d_conv_state_buf, conv_state_bytes, cudaMemcpyDeviceToDevice, compute_stream));
}

std::vector<int> InklingEngine::decode_step_mtp(int anchor_token, int depth) {
    // 1. Draft `depth` tokens (default 7 -> total verify window = 1 anchor + 7 drafts = 8!)
    std::vector<int> drafted;
    mtp_draft(anchor_token, depth, drafted);

    // Optional confidence-gated adaptive verify truncation (ds41d Change 90, 100% lossless exact parity!):
    int eff_depth = static_cast<int>(drafted.size());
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

    std::vector<int> verify_in;
    verify_in.reserve(1 + eff_depth);
    verify_in.push_back(anchor_token);
    for (int t : drafted) verify_in.push_back(t);

    // 2. Backup conv states & verify all `1 + eff_depth` tokens in ONE parallel forward pass (recording conv hist)!
    backup_conv_states();
    int start_pos = cur_pos;
    std::vector<int> target_greedy;
    forward_chunk(verify_in.data(), static_cast<int>(verify_in.size()), /*all_logits=*/true, /*capture_taps=*/true, target_greedy, nullptr, /*capture_conv_hist=*/true);

    // 3. Exact lossless greedy verification: compare target_greedy[i] vs drafted[i]
    std::vector<int> accepted;
    int n_verified_rows = 1; // at least anchor_token's next token (target_greedy[0]) is ALWAYS accepted!
    for (int i = 0; i < eff_depth; ++i) {
        accepted.push_back(target_greedy[i]);
        if (target_greedy[i] == drafted[i]) {
            n_verified_rows++;
        } else {
            break;
        }
    }
    if (static_cast<int>(accepted.size()) == eff_depth && n_verified_rows == 1 + eff_depth) {
        // Bonus token from final verified draft!
        accepted.push_back(target_greedy[eff_depth]);
    }

    // 4. Absorb ONLY the `n_verified_rows` accepted rows' taps into MTP KV cache!
    mtp_absorb(start_pos, n_verified_rows);

    // 5. If partial acceptance (< 1 + depth), rewind ALL 192 conv states in 5 us using tf_ink2_conv_rewind!
    if (n_verified_rows < static_cast<int>(verify_in.size())) {
        launch_ink2_conv_rewind(
            reinterpret_cast<const InkRewindSite*>(d_rewind_sites),
            reinterpret_cast<const char*>(d_conv_bak_buf),
            reinterpret_cast<const char*>(d_conv_hist_buf),
            kNumLayers * 4, H, 0, 0, n_verified_rows, compute_stream);
        cur_pos = start_pos + n_verified_rows;
    }
    return accepted;
}

}  // namespace inkd
