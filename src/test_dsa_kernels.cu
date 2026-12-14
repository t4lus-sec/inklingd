// Exact CPU-vs-GPU unit test for ALL Gate-2 v2 Blackwell sm_120a DSA + FP8 Global KV kernels:
//   1. FP8 TC mma.m16n8k32 + Warp-Register 6-head LogSumExp vs CPU FP64
//   2. 100% Deterministic Sorted O(L) Radix-Histogram Top-K (strictly ascending + exact threshold!)
//   3. Tensor Core m16n8k16 Prefill Sparse Attention + Causal Virtual Summary Token vs Decode Split-K vs CPU FP64!
#include "inkd_dsa.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using namespace inkd;

#define CK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
static float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float ord16_to_f(uint16_t o) {
    uint32_t u = static_cast<uint32_t>(o) << 16;
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    u ^= mask;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int ring = 4096;
    const int L = 3600;
    const int rows = 13;
    const int q_start = L - rows;
    const int k_far = 512;
    const int max_blks = (ring / kDsaPrefixBlk) + 2;
    const float virt_c = 0.25f;

    std::vector<uint16_t> h_kc(8 * ring * 128, 0), h_vc(8 * ring * 128, 0);
    std::vector<uint16_t> h_qp(rows * 48 * 128), h_rt(rows * 48 * 1024), h_sk(rows * 48), h_gt(rows * 48 * 128);
    std::vector<float> h_wk(8 * 128 * 32), h_wq(48 * 128 * 32), h_alpha(48), h_qb(48);
    for (int g = 0; g < 8; ++g)
        for (int s = 0; s < L; ++s)
            for (int d = 0; d < 128; ++d) {
                h_kc[(g * ring + s) * 128 + d] = f2bf(nd(rng) + 0.1f);
                h_vc[(g * ring + s) * 128 + d] = f2bf(nd(rng) - 0.05f);
            }
    for (auto& x : h_qp) x = f2bf(nd(rng));
    for (auto& x : h_rt) x = f2bf(nd(rng) * 0.2f);
    for (auto& x : h_sk) x = f2bf(nd(rng));
    for (auto& x : h_gt) x = f2bf(nd(rng));
    for (auto& x : h_wk) x = nd(rng) * 0.2f;
    for (auto& x : h_wq) x = nd(rng) * 0.2f;
    for (int h = 0; h < 48; ++h) { h_alpha[h] = 0.088388f * (0.8f + 0.01f * h); h_qb[h] = -0.3f + 0.02f * h; }

    std::vector<int> h_kpos(L), h_rpos(rows);
    for (int i = 0; i < L; ++i) h_kpos[i] = i;
    for (int i = 0; i < rows; ++i) h_rpos[i] = q_start + i;

    uint16_t *d_kc, *d_vc, *d_qp, *d_rt, *d_sk, *d_gt, *d_out_pf, *d_out_dec, *d_scores;
    float *d_wk, *d_wq, *d_alpha, *d_qb, *d_iqs, *d_po, *d_ksum, *d_vsum;
    float2 *d_pml;
    __nv_fp8_e4m3 *d_ik, *d_iq;
    half *d_iks;
    int *d_kpos, *d_rpos, *d_topk;

    CK(cudaMalloc(&d_kc, h_kc.size() * 2)); CK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_vc, h_vc.size() * 2)); CK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qp, h_qp.size() * 2)); CK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_rt, h_rt.size() * 2)); CK(cudaMemcpy(d_rt, h_rt.data(), h_rt.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sk, h_sk.size() * 2)); CK(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gt, h_gt.size() * 2)); CK(cudaMemcpy(d_gt, h_gt.data(), h_gt.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wk, h_wk.size() * 4)); CK(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wq, h_wq.size() * 4)); CK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_alpha, 48 * 4));       CK(cudaMemcpy(d_alpha, h_alpha.data(), 48 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qb, 48 * 4));          CK(cudaMemcpy(d_qb, h_qb.data(), 48 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kpos, L * 4));         CK(cudaMemcpy(d_kpos, h_kpos.data(), L * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_rpos, rows * 4));      CK(cudaMemcpy(d_rpos, h_rpos.data(), rows * 4, cudaMemcpyHostToDevice));

    CK(cudaMalloc(&d_ik, 8 * ring * 32));
    CK(cudaMalloc(&d_iks, 8 * ring * 2));
    CK(cudaMalloc(&d_ksum, 8 * max_blks * 128 * 4));
    CK(cudaMalloc(&d_vsum, 8 * max_blks * 128 * 4));
    CK(cudaMalloc(&d_iq, rows * 48 * 32));
    CK(cudaMalloc(&d_iqs, rows * 48 * 4));
    CK(cudaMalloc(&d_scores, rows * 8 * ring * 2));
    CK(cudaMalloc(&d_topk, rows * 8 * k_far * 4));
    CK(cudaMalloc(&d_out_pf, rows * 48 * 128 * 2));
    CK(cudaMalloc(&d_out_dec, rows * 48 * 128 * 2));
    CK(cudaMalloc(&d_po, rows * 48 * 8 * 128 * 4));
    CK(cudaMalloc(&d_pml, rows * 48 * 8 * sizeof(float2)));

    ink_dsa_project_k<false><<<dim3(L, 8), 32>>>(d_kc, nullptr, d_wk, d_kpos, d_ik, d_iks, ring);
    ink_dsa_update_kv_prefix<false><<<8, 128>>>(d_kc, nullptr, d_vc, nullptr, d_ksum, d_vsum, ring, max_blks, 1, (L - 32) / kDsaPrefixBlk);
    ink_dsa_project_q<<<dim3(rows, 48), 32>>>(d_qp, d_wq, d_alpha, d_iq, d_iqs);
    int max_far_hi = (q_start + rows - 1) - kDsaWLocal;
    int n_kblk = ((max_far_hi - kDsaWSink + 1) + 2047) / 2048;
    ink_dsa_score_fp8_tc<<<dim3(n_kblk, 8, (rows + 7) / 8), 128>>>(
        d_iq, d_iqs, d_ik, d_iks, d_qb, d_rpos, d_scores, 0, rows, ring, 2048, max_far_hi, ring);
    ink_dsa_topk_hist<<<dim3(rows, 8), 256>>>(d_scores, d_rpos, d_topk, 0, ring, k_far);
    const float sc = 1.0f / sqrtf(128.0f);
    ink_dsa_attn_prefill_tc<false><<<dim3(rows, 8), 128>>>(
        d_qp, d_kc, nullptr, d_vc, nullptr, d_rt, d_sk, d_gt, d_rpos, d_topk,
        d_ksum, d_vsum, d_out_pf, 0, ring, max_blks, k_far, 1, sc, virt_c);
    ink_dsa_attn_decode_split<false><<<dim3(rows, 8, 8), 192>>>(
        d_qp, d_kc, nullptr, d_vc, nullptr, d_rt, d_rpos, d_topk,
        d_po, d_pml, ring, k_far, 1, 8, sc);
    ink_dsa_merge_splits<<<rows * 48, 128>>>(
        d_po, d_pml, d_qp, d_ksum, d_vsum, d_sk, d_gt, d_rpos, d_out_dec, 8, max_blks, k_far, 1, sc, virt_c);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_fp8_e4m3> h_ik(8 * ring * 32), h_iq(rows * 48 * 32);
    std::vector<half> h_iks(8 * ring);
    std::vector<float> h_iqs(rows * 48);
    std::vector<uint16_t> h_sc(rows * 8 * ring), h_pf(rows * 48 * 128), h_dec(rows * 48 * 128);
    std::vector<int> h_tk(rows * 8 * k_far);
    CK(cudaMemcpy(h_ik.data(), d_ik, h_ik.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_iks.data(), d_iks, h_iks.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_iq.data(), d_iq, h_iq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_iqs.data(), d_iqs, h_iqs.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tk.data(), d_topk, h_tk.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_pf.data(), d_out_pf, h_pf.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dec.data(), d_out_dec, h_dec.size() * 2, cudaMemcpyDeviceToHost));

    // Check 1: FP8 TC Score
    double max_sc_err = 0.0;
    for (int r : {0, 1, 7, rows - 1}) {
        int far_hi = h_rpos[r] - kDsaWLocal;
        for (int kvh = 0; kvh < 8; ++kvh) {
            for (int kp = kDsaWSink; kp <= far_hi; kp += 17) {
                double logits[6], mx = -1e30;
                for (int m = 0; m < 6; ++m) {
                    int h = kvh * 6 + m;
                    double dot = 0.0;
                    for (int j = 0; j < 32; ++j)
                        dot += double(float(h_iq[(r * 48 + h) * 32 + j])) * double(float(h_ik[(kvh * ring + kp) * 32 + j]));
                    logits[m] = dot * double(h_iqs[r * 48 + h]) * double(__half2float(h_iks[kvh * ring + kp])) + double(h_qb[h]);
                    mx = std::max(mx, logits[m]);
                }
                double s = 0.0;
                for (int m = 0; m < 6; ++m) s += std::exp(logits[m] - mx);
                max_sc_err = std::max(max_sc_err, std::abs((mx + std::log(s)) - ord16_to_f(h_sc[(r * 8 + kvh) * ring + (kp - kDsaWSink)])));
            }
        }
    }
    printf("[TEST 1] FP8 TC mma.m16n8k32 + Warp-LSE max abs err: %.6f %s\n", max_sc_err, (max_sc_err < 0.05) ? "PASS!" : "FAIL!");

    // Check 2: Deterministic STRICTLY ASCENDING Sorted Top-K!
    bool topk_ok = true;
    for (int r = 0; r < rows; ++r) {
        int far_hi = h_rpos[r] - kDsaWLocal;
        int n_far = far_hi - kDsaWSink + 1;
        for (int kvh = 0; kvh < 8; ++kvh) {
            std::vector<uint16_t> sorted_sc(n_far);
            for (int i = 0; i < n_far; ++i) sorted_sc[i] = h_sc[(r * 8 + kvh) * ring + i];
            std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (n_far - k_far), sorted_sc.end());
            uint16_t ref_thr = sorted_sc[n_far - k_far];
            int prev_kp = -1;
            for (int j = 0; j < k_far; ++j) {
                int kp = h_tk[(r * 8 + kvh) * k_far + j];
                if (kp < kDsaWSink || kp > far_hi || kp <= prev_kp) topk_ok = false;
                if (h_sc[(r * 8 + kvh) * ring + (kp - kDsaWSink)] < ref_thr) topk_ok = false;
                prev_kp = kp;
            }
        }
    }
    printf("[TEST 2] Deterministic STRICTLY SORTED Radix-Histogram Top-%d: %s\n", k_far, topk_ok ? "PASS!" : "FAIL!");

    // Check 3: Tensor Core Prefill vs Decode Split-K parity AND vs CPU FP64 (WITH Causal Virtual Summary Token!)
    double max_pf_dec = 0.0, max_cpu_err = 0.0;
    for (size_t i = 0; i < h_pf.size(); ++i)
        max_pf_dec = std::max(max_pf_dec, double(std::abs(bf2f(h_pf[i]) - bf2f(h_dec[i]))));

    for (int r : {0, rows - 1}) {
        int pos = h_rpos[r];
        int blk = (pos - kDsaWLocal + 1) / kDsaPrefixBlk;
        int n_drop = (pos - kDsaWLocal - kDsaWSink + 1) - k_far;
        int n_blk = blk * kDsaPrefixBlk - kDsaWSink;
        for (int kvh = 0; kvh < 8; ++kvh) {
            std::vector<double> kbar(128, 0.0), vbar(128, 0.0);
            for (int s = kDsaWSink; s < blk * kDsaPrefixBlk; ++s) {
                for (int d = 0; d < 128; ++d) {
                    kbar[d] += double(bf2f(h_kc[(kvh * ring + s) * 128 + d]));
                    vbar[d] += double(bf2f(h_vc[(kvh * ring + s) * 128 + d]));
                }
            }
            for (int d = 0; d < 128; ++d) { kbar[d] /= n_blk; vbar[d] /= n_blk; }

            std::vector<int> keys;
            for (int i = 0; i < kDsaWSink; ++i) keys.push_back(i);
            for (int i = 0; i < k_far; ++i) keys.push_back(h_tk[(r * 8 + kvh) * k_far + i]);
            for (int i = pos - kDsaWLocal + 1; i <= pos; ++i) keys.push_back(i);
            for (int m = 0; m < 6; ++m) {
                int h = kvh * 6 + m;
                size_t rh = static_cast<size_t>(r) * 48 + h;
                std::vector<double> scores(keys.size());
                double mx = double(bf2f(h_sk[rh]));
                for (size_t j = 0; j < keys.size(); ++j) {
                    int kp = keys[j];
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += double(bf2f(h_qp[rh * 128 + d])) * double(bf2f(h_kc[(kvh * ring + kp) * 128 + d]));
                    double s = dot * sc + ((pos - kp < 1024) ? double(bf2f(h_rt[rh * 1024 + (pos - kp)])) : 0.0);
                    scores[j] = s;
                    mx = std::max(mx, s);
                }
                double qk_bar = 0.0;
                for (int d = 0; d < 128; ++d) qk_bar += double(bf2f(h_qp[rh * 128 + d])) * kbar[d];
                double vlogit = qk_bar * sc + std::log(double(n_drop)) + double(virt_c);
                mx = std::max(mx, vlogit);

                double den = std::exp(double(bf2f(h_sk[rh])) - mx) + std::exp(vlogit - mx);
                double ev = std::exp(vlogit - mx);
                std::vector<double> o(128, 0.0);
                for (int d = 0; d < 128; ++d) o[d] = ev * vbar[d];
                for (size_t j = 0; j < keys.size(); ++j) {
                    double p = std::exp(scores[j] - mx);
                    den += p;
                    int kp = keys[j];
                    for (int d = 0; d < 128; ++d) o[d] += p * double(bf2f(h_vc[(kvh * ring + kp) * 128 + d]));
                }
                for (int d = 0; d < 128; ++d) {
                    double y = (o[d] / den) / (1.0 + std::exp(-double(bf2f(h_gt[rh * 128 + d]))));
                    max_cpu_err = std::max(max_cpu_err, std::abs(y - double(bf2f(h_pf[rh * 128 + d]))));
                }
            }
        }
    }
    printf("[TEST 3] TensorCore Prefill vs Decode max diff: %.6f | vs CPU FP64 (+VirtTok): %.6f %s\n",
           max_pf_dec, max_cpu_err, (max_pf_dec < 0.01 && max_cpu_err < 0.02) ? "PASS!" : "FAIL!");

    return (max_sc_err < 0.05 && topk_ok && max_pf_dec < 0.01 && max_cpu_err < 0.02) ? 0 : 1;
}
