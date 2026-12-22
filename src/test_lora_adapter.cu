// Lightweight (<0.5 GiB VRAM) CUDA unit test for Hot-Loadable L0..47 LoRA + Router + AttnRes Adapter Support:
//   Test 1: B = 0 zero-init LoRA produces EXACT 0.000000 max diff (bit-identical) vs base across rows=1, 7, 256.
//   Test 2: Random non-zero A, B matches CPU FP64 reference `y + scale * (x @ A^T) @ B^T` to < 1e-3 across
//           rows=1 (decode), rows=7 (MTP verify), rows=256 (prefill), ranks r in {16, 24, 32, 64}, and all 5 proj shapes!
//   Test 3: Real `adapter_rl_48l.safetensors` metadata/tensor loading + CUDA Graph capture + in-place hot-reload
//           WITHOUT re-capturing the graph + stock reset (`""`) with ZERO drift on routers & AttnRes queries!
#include "inkd_lora.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace inkd;

#define CK(c)                                                                                                  \
    do {                                                                                                       \
        cudaError_t _e = (c);                                                                                  \
        if (_e != cudaSuccess) {                                                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));             \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

#define CKB(c)                                                                                                 \
    do {                                                                                                       \
        cublasStatus_t _s = (c);                                                                               \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                                     \
            fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, static_cast<int>(_s));             \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Minimal safetensors writer for self-contained unit testing (supports BF16, F32, and __metadata__).
struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors_file(
    const std::string& path,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    const std::vector<StEntry>& entries
) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        for (size_t i = 0; i < metadata.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
        }
        hdr << "}";
        first = false;
    }
    size_t offset = 0;
    for (const auto& e : entries) {
        if (!first) hdr << ",";
        first = false;
        size_t end_off = offset + e.bytes.size();
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
        offset = end_off;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    uint64_t hlen = hstr.size();

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot create " + path);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
}

template <typename T>
static StEntry make_st_entry(const std::string& name, const std::string& dtype,
                             const std::vector<int64_t>& shape, const std::vector<T>& data) {
    StEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = shape;
    e.bytes.resize(data.size() * sizeof(T));
    if (!data.empty()) std::memcpy(e.bytes.data(), data.data(), e.bytes.size());
    return e;
}

static double cpu_lora_max_err(
    const std::vector<uint16_t>& h_x,
    const std::vector<uint16_t>& h_A,
    const std::vector<uint16_t>& h_B,
    const std::vector<uint16_t>& h_y_base,
    const std::vector<uint16_t>& h_y_gpu,
    double scale, int M, int N, int K, int r,
    int& n_bit_diff
) {
    // Compute exact CPU FP64 reference: H[M, r] = X @ A^T; Y_ref[M, N] = Y_base + scale * (H @ B^T)
    std::vector<double> H_ref(static_cast<size_t>(M) * r, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            const uint16_t* xr = h_x.data() + static_cast<size_t>(m) * K;
            const uint16_t* ar = h_A.data() + static_cast<size_t>(j) * K;
            for (int k = 0; k < K; ++k) {
                s += static_cast<double>(bf2f(xr[k])) * static_cast<double>(bf2f(ar[k]));
            }
            H_ref[static_cast<size_t>(m) * r + j] = s;
        }
    }
    double max_abs_err = 0.0;
    n_bit_diff = 0;
    // Check all rows for small M, and deterministic sample + boundary rows for M=256 so CPU FP64 check runs in <0.5s!
    std::vector<int> check_rows;
    if (M <= 16) {
        for (int m = 0; m < M; ++m) check_rows.push_back(m);
    } else {
        for (int m : {0, 1, 15, 16, 31, 32, 63, 127, 128, 254, 255}) {
            if (m < M) check_rows.push_back(m);
        }
    }
    for (int m : check_rows) {
        for (int n = 0; n < N; ++n) {
            double dot = 0.0;
            const uint16_t* br = h_B.data() + static_cast<size_t>(n) * r;
            for (int j = 0; j < r; ++j) {
                dot += H_ref[static_cast<size_t>(m) * r + j] * static_cast<double>(bf2f(br[j]));
            }
            size_t idx = static_cast<size_t>(m) * N + n;
            double ref = static_cast<double>(bf2f(h_y_base[idx])) + scale * dot;
            double got = static_cast<double>(bf2f(h_y_gpu[idx]));
            max_abs_err = std::max(max_abs_err, std::abs(ref - got));
            if (h_y_gpu[idx] != f2bf(static_cast<float>(ref))) n_bit_diff++;
        }
    }
    return max_abs_err;
}

int main() {
    CK(cudaSetDevice(0));
    cublasHandle_t cublas = nullptr;
    CKB(cublasCreate(&cublas));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::mt19937 rng(20261214);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    bool all_ok = true;

    // ---------------------------------------------------------------------------------------------
    // TEST 1: B = 0 zero-init LoRA produces EXACT 0.000000 max diff (bit-identical) vs base
    // ---------------------------------------------------------------------------------------------
    {
        double worst_zero_diff = 0.0;
        int bit_diffs = 0;
        struct Case { int M; int N; int K; int r; const char* tag; };
        std::vector<Case> cases = {
            {1,   6144, 4608, 32, "rows=1   q/gate r=32"},
            {7,   6144, 4608, 32, "rows=7   q/gate r=32"},
            {256, 6144, 4608, 32, "rows=256 q/gate r=32"},
            {1,   1024, 4608, 32, "rows=1   k/v    r=32"},
            {7,   4608, 6144, 32, "rows=7   o      r=32"},
            {256, 4608, 6144, 64, "rows=256 o      r=64"},
        };
        for (const auto& c : cases) {
            std::vector<uint16_t> h_x(static_cast<size_t>(c.M) * c.K);
            std::vector<uint16_t> h_A(static_cast<size_t>(c.r) * c.K);
            std::vector<uint16_t> h_B(static_cast<size_t>(c.N) * c.r, 0);  // EXACT ZERO B!
            std::vector<uint16_t> h_y(static_cast<size_t>(c.M) * c.N);
            for (auto& v : h_x) v = f2bf(nd(rng) * 0.5f);
            for (auto& v : h_A) v = f2bf(nd(rng) * 0.05f);
            for (auto& v : h_y) v = f2bf(nd(rng) * 0.5f);

            uint16_t *d_x, *d_A, *d_B, *d_y;
            float *d_h, *d_sc;
            float h_sc = 2.0f;
            CK(cudaMalloc(&d_x, h_x.size() * 2)); CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_A, h_A.size() * 2)); CK(cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_B, h_B.size() * 2)); CK(cudaMemcpy(d_B, h_B.data(), h_B.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_y, h_y.size() * 2)); CK(cudaMemcpy(d_y, h_y.data(), h_y.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_h, static_cast<size_t>(c.M) * c.r * 4));
            CK(cudaMalloc(&d_sc, 4)); CK(cudaMemcpy(d_sc, &h_sc, 4, cudaMemcpyHostToDevice));

            ink_lora_residual_add(cublas, d_x, d_A, d_B, d_y, d_h, d_sc, h_sc, c.M, c.N, c.K, c.r, st);
            CK(cudaStreamSynchronize(st));

            std::vector<uint16_t> h_out(h_y.size());
            CK(cudaMemcpy(h_out.data(), d_y, h_out.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_y.size(); ++i) {
                worst_zero_diff = std::max(worst_zero_diff, static_cast<double>(std::abs(bf2f(h_out[i]) - bf2f(h_y[i]))));
                if (h_out[i] != h_y[i]) bit_diffs++;
            }
            cudaFree(d_x); cudaFree(d_A); cudaFree(d_B); cudaFree(d_y); cudaFree(d_h); cudaFree(d_sc);
        }
        bool pass1 = (worst_zero_diff == 0.0 && bit_diffs == 0);
        printf("[TEST 1] B=0 zero-init LoRA (rows=1,7,256; all proj shapes): max_diff=%.6f bit_diffs=%d -> %s\n",
               worst_zero_diff, bit_diffs, pass1 ? "PASS!" : "FAIL!");
        all_ok &= pass1;
    }

    // ---------------------------------------------------------------------------------------------
    // TEST 2: Random non-zero A, B vs CPU FP64 reference < 1e-3 across rows=1, 7, 256 & ranks 16..64
    // ---------------------------------------------------------------------------------------------
    {
        struct Case { int M; int N; int K; int r; float scale; const char* tag; };
        std::vector<Case> cases = {
            {1,   6144, 4608, 32, 2.0f,  "rows=1   q/gate r=32"},
            {7,   6144, 4608, 32, 2.0f,  "rows=7   q/gate r=32"},
            {256, 6144, 4608, 32, 2.0f,  "rows=256 q/gate r=32"},
            {1,   1024, 4608, 32, 1.0f,  "rows=1   k/v    r=32"},
            {7,   1024, 4608, 16, 2.0f,  "rows=7   k/v    r=16"},
            {256, 1024, 4608, 24, 1.5f,  "rows=256 k/v    r=24"},
            {1,   4608, 6144, 64, 0.5f,  "rows=1   o      r=64"},
            {7,   4608, 6144, 32, 2.0f,  "rows=7   o      r=32"},
            {256, 4608, 6144, 64, 0.5f,  "rows=256 o      r=64"},
        };
        double worst_err = 0.0;
        bool pass2 = true;
        for (const auto& c : cases) {
            std::vector<uint16_t> h_x(static_cast<size_t>(c.M) * c.K);
            std::vector<uint16_t> h_A(static_cast<size_t>(c.r) * c.K);
            std::vector<uint16_t> h_B(static_cast<size_t>(c.N) * c.r);
            std::vector<uint16_t> h_y(static_cast<size_t>(c.M) * c.N);
            // Realistic activation/LoRA magnitudes (|y_out| ~ O(0.1..0.2) so BF16 ULP <= 5e-4)
            for (auto& v : h_x) v = f2bf(nd(rng) * 0.15f);
            for (auto& v : h_A) v = f2bf(nd(rng) * 0.015f);
            for (auto& v : h_B) v = f2bf(nd(rng) * 0.015f);
            for (auto& v : h_y) v = f2bf(nd(rng) * 0.05f);

            uint16_t *d_x, *d_A, *d_B, *d_y;
            float *d_h, *d_sc;
            CK(cudaMalloc(&d_x, h_x.size() * 2)); CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_A, h_A.size() * 2)); CK(cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_B, h_B.size() * 2)); CK(cudaMemcpy(d_B, h_B.data(), h_B.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_y, h_y.size() * 2)); CK(cudaMemcpy(d_y, h_y.data(), h_y.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_h, static_cast<size_t>(c.M) * c.r * 4));
            CK(cudaMalloc(&d_sc, 4)); CK(cudaMemcpy(d_sc, &c.scale, 4, cudaMemcpyHostToDevice));

            ink_lora_residual_add(cublas, d_x, d_A, d_B, d_y, d_h, d_sc, c.scale, c.M, c.N, c.K, c.r, st);
            CK(cudaStreamSynchronize(st));

            std::vector<uint16_t> h_out(h_y.size());
            CK(cudaMemcpy(h_out.data(), d_y, h_out.size() * 2, cudaMemcpyDeviceToHost));

            int n_bd = 0;
            double err = cpu_lora_max_err(h_x, h_A, h_B, h_y, h_out, c.scale, c.M, c.N, c.K, c.r, n_bd);
            worst_err = std::max(worst_err, err);
            bool ok = (err < 1e-3);
            pass2 &= ok;
            printf("  [TEST 2 %s] max_abs_err_vs_FP64=%.6f (bf16_1ulp_diffs=%d) -> %s\n",
                   c.tag, err, n_bd, ok ? "PASS" : "FAIL");
            cudaFree(d_x); cudaFree(d_A); cudaFree(d_B); cudaFree(d_y); cudaFree(d_h); cudaFree(d_sc);
        }
        printf("[TEST 2] Non-zero random LoRA vs CPU FP64 summary: worst_err=%.6f (< 1e-3) -> %s\n",
               worst_err, pass2 ? "PASS!" : "FAIL!");
        all_ok &= pass2;
    }

    // ---------------------------------------------------------------------------------------------
    // TEST 3: Real safetensors adapter + CUDA Graph capture + In-Place Hot Reload + Zero-Drift Stock Reset
    // ---------------------------------------------------------------------------------------------
    {
        const int r = 32;
        const int L_test_local = 1;
        const int L_test_global = 5;

        // Allocate synthetic pristine base routers & AttnRes queries for layers 1 & 5 + output_query
        AdapterBaseBackup bak;
        bak.captured = true;
        bak.output_query.resize(kHidden);
        for (auto& v : bak.output_query) v = nd(rng) * 0.2f;

        NativeAdapterTargets dst{};
        CK(cudaMalloc(&dst.d_output_query, kHidden * sizeof(float)));
        for (int l : {L_test_local, L_test_global}) {
            bak.router_w[l].resize(static_cast<size_t>(kNumExperts) * kHidden);
            bak.router_bias[l].resize(kNumExperts);
            bak.attn_q[l].resize(static_cast<size_t>((l % 6 == 5) ? 3 : 1) * kHidden);
            bak.mlp_q[l].resize(kHidden);
            for (auto& v : bak.router_w[l]) v = f2bf(nd(rng) * 0.1f);
            for (auto& v : bak.router_bias[l]) v = nd(rng) * 0.1f;
            for (auto& v : bak.attn_q[l]) v = nd(rng) * 0.1f;
            for (auto& v : bak.mlp_q[l]) v = nd(rng) * 0.1f;
            CK(cudaMalloc(&dst.d_router_w[l], bak.router_w[l].size() * sizeof(uint16_t)));
            CK(cudaMalloc(&dst.d_router_bias[l], bak.router_bias[l].size() * sizeof(float)));
            CK(cudaMalloc(&dst.d_attn_q[l], bak.attn_q[l].size() * sizeof(float)));
            CK(cudaMalloc(&dst.d_mlp_q[l], bak.mlp_q[l].size() * sizeof(float)));
        }
        restore_native_from_backup(bak, dst);

        // Generate two distinct safetensors adapters (v1: alpha=64, v2: alpha=32)
        auto build_adapter = [&](const std::string& path, float alpha,
                                 std::vector<uint16_t>& out_qA, std::vector<uint16_t>& out_qB,
                                 std::vector<uint16_t>& out_rw, std::vector<float>& out_rb,
                                 std::vector<float>& out_aq, std::vector<float>& out_mq,
                                 std::vector<float>& out_oq) {
            out_qA.resize(static_cast<size_t>(r) * 4608);
            out_qB.resize(static_cast<size_t>(6144) * r);
            for (auto& v : out_qA) v = f2bf(nd(rng) * 0.015f);
            for (auto& v : out_qB) v = f2bf(nd(rng) * 0.015f);
            out_rw.resize(static_cast<size_t>(kNumExperts) * kHidden);
            out_rb.resize(kNumExperts);
            out_aq.resize(3ull * kHidden);
            out_mq.resize(kHidden);
            out_oq.resize(kHidden);
            for (auto& v : out_rw) v = f2bf(nd(rng) * 0.1f);
            for (auto& v : out_rb) v = nd(rng) * 0.1f;
            for (auto& v : out_aq) v = nd(rng) * 0.1f;
            for (auto& v : out_mq) v = nd(rng) * 0.1f;
            for (auto& v : out_oq) v = nd(rng) * 0.2f;

            std::vector<StEntry> entries;
            entries.push_back(make_st_entry("layers.5.q.lora_A", "BF16", {r, 4608}, out_qA));
            entries.push_back(make_st_entry("layers.5.q.lora_B", "BF16", {6144, r}, out_qB));
            entries.push_back(make_st_entry("layers.5.mlp.gate.weight", "BF16", {kNumExperts, kHidden}, out_rw));
            entries.push_back(make_st_entry("layers.5.mlp.gate.bias", "F32", {kNumExperts}, out_rb));
            entries.push_back(make_st_entry("layers.5.attn_q", "F32", {3, kHidden}, out_aq));
            entries.push_back(make_st_entry("layers.5.mlp_q", "F32", {1, kHidden}, out_mq));
            entries.push_back(make_st_entry("output_query", "F32", {kHidden}, out_oq));

            std::vector<std::pair<std::string, std::string>> meta = {
                {"lora_rank", std::to_string(r)},
                {"lora_alpha", std::to_string(alpha)},
            };
            write_safetensors_file(path, meta, entries);
        };

        const std::string p_v1 = "/tmp/test_adapter_rl_48l_v1.safetensors";
        const std::string p_v2 = "/tmp/test_adapter_rl_48l_v2.safetensors";
        std::vector<uint16_t> v1_A, v1_B, v1_rw, v2_A, v2_B, v2_rw;
        std::vector<float> v1_rb, v1_aq, v1_mq, v1_oq, v2_rb, v2_aq, v2_mq, v2_oq;
        build_adapter(p_v1, 64.0f, v1_A, v1_B, v1_rw, v1_rb, v1_aq, v1_mq, v1_oq);
        build_adapter(p_v2, 32.0f, v2_A, v2_B, v2_rw, v2_rb, v2_aq, v2_mq, v2_oq);

        LoraAdapterState lora;
        LoraLoadStats st1 = load_adapter_safetensors(p_v1, 256, lora, bak, dst);
        void* saved_slab = lora.d_slab;
        void* saved_scales = lora.d_scales;
        void* saved_htmp = lora.d_h_tmp;

        // Prepare input X & base Y for rows=7 (MTP verify) and CAPTURE A CUDA GRAPH!
        const int M = 7, N = 6144, K = 4608;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * K), h_y0(static_cast<size_t>(M) * N);
        for (auto& v : h_x) v = f2bf(nd(rng) * 0.15f);
        for (auto& v : h_y0) v = f2bf(nd(rng) * 0.05f);
        uint16_t *d_x, *d_y, *d_y_base;
        CK(cudaMalloc(&d_x, h_x.size() * 2));
        CK(cudaMalloc(&d_y, h_y0.size() * 2));
        CK(cudaMalloc(&d_y_base, h_y0.size() * 2));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y_base, h_y0.data(), h_y0.size() * 2, cudaMemcpyHostToDevice));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        CK(cudaMemcpyAsync(d_y, d_y_base, h_y0.size() * 2, cudaMemcpyDeviceToDevice, st));
        ink_lora_residual_add(cublas, d_x, lora.d_A[L_test_global][kLoraQ], lora.d_B[L_test_global][kLoraQ],
                              d_y, lora.d_h_tmp, lora.scale_ptr(L_test_global, kLoraQ), 0.0f,
                              M, N, K, r, st);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(gr));

        // 3a. Execute captured graph with adapter v1 (scale = 64/32 = 2.0)
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> h_out_v1(h_y0.size());
        CK(cudaMemcpy(h_out_v1.data(), d_y, h_out_v1.size() * 2, cudaMemcpyDeviceToHost));
        int bd1 = 0;
        double err_v1 = cpu_lora_max_err(h_x, v1_A, v1_B, h_y0, h_out_v1, 2.0, M, N, K, r, bd1);

        // 3b. HOT-RELOAD adapter v2 IN-PLACE WITHOUT re-capturing CUDA Graph!
        LoraLoadStats st2 = load_adapter_safetensors(p_v2, 256, lora, bak, dst);
        bool ptrs_unchanged = (lora.d_slab == saved_slab && lora.d_scales == saved_scales && lora.d_h_tmp == saved_htmp);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> h_out_v2(h_y0.size());
        CK(cudaMemcpy(h_out_v2.data(), d_y, h_out_v2.size() * 2, cudaMemcpyDeviceToHost));
        int bd2 = 0;
        double err_v2 = cpu_lora_max_err(h_x, v2_A, v2_B, h_y0, h_out_v2, 1.0, M, N, K, r, bd2);

        // Verify v2 native weights loaded properly (router_w, router_bias, attn_q, mlp_q, output_query)
        std::vector<float> got_oq(kHidden), got_aq(3 * kHidden), got_mq(kHidden), got_rb(kNumExperts);
        std::vector<uint16_t> got_rw(static_cast<size_t>(kNumExperts) * kHidden);
        CK(cudaMemcpy(got_oq.data(), dst.d_output_query, got_oq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_aq.data(), dst.d_attn_q[L_test_global], got_aq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_mq.data(), dst.d_mlp_q[L_test_global], got_mq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_rb.data(), dst.d_router_bias[L_test_global], got_rb.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_rw.data(), dst.d_router_w[L_test_global], got_rw.size() * 2, cudaMemcpyDeviceToHost));
        bool v2_native_ok = (got_oq == v2_oq && got_aq == v2_aq && got_mq == v2_mq && got_rb == v2_rb && got_rw == v2_rw);

        // 3c. HOT-RELOAD empty path "" -> reset to pristine stock with ZERO DRIFT!
        (void)load_adapter_safetensors("", 256, lora, bak, dst);
        CK(cudaGraphLaunch(exec, st));  // Even launching the SAME captured graph produces 0.000000 diff!
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> h_out_stock(h_y0.size());
        CK(cudaMemcpy(h_out_stock.data(), d_y, h_out_stock.size() * 2, cudaMemcpyDeviceToHost));
        double stock_lora_diff = 0.0;
        for (size_t i = 0; i < h_y0.size(); ++i) {
            stock_lora_diff = std::max(stock_lora_diff, static_cast<double>(std::abs(bf2f(h_out_stock[i]) - bf2f(h_y0[i]))));
        }

        CK(cudaMemcpy(got_oq.data(), dst.d_output_query, got_oq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_aq.data(), dst.d_attn_q[L_test_global], got_aq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_mq.data(), dst.d_mlp_q[L_test_global], got_mq.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_rb.data(), dst.d_router_bias[L_test_global], got_rb.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_rw.data(), dst.d_router_w[L_test_global], got_rw.size() * 2, cudaMemcpyDeviceToHost));
        bool stock_zero_drift = (got_oq == bak.output_query &&
                                 got_aq == bak.attn_q[L_test_global] &&
                                 got_mq == bak.mlp_q[L_test_global] &&
                                 got_rb == bak.router_bias[L_test_global] &&
                                 got_rw == bak.router_w[L_test_global]);

        bool pass3 = (st1.rank == 32 && st1.alpha == 64.0f && st2.rank == 32 && st2.alpha == 32.0f &&
                      ptrs_unchanged && err_v1 < 1e-3 && err_v2 < 1e-3 &&
                      v2_native_ok && stock_lora_diff == 0.0 && stock_zero_drift);
        printf("[TEST 3] Safetensors + CUDA-Graph In-Place Hot-Reload + Stock Zero-Drift:\n"
               "  v1_err=%.6f v2_err=%.6f ptrs_unchanged=%d v2_native_ok=%d stock_lora_diff=%.6f zero_drift=%d -> %s\n",
               err_v1, err_v2, ptrs_unchanged ? 1 : 0, v2_native_ok ? 1 : 0, stock_lora_diff,
               stock_zero_drift ? 1 : 0, pass3 ? "PASS!" : "FAIL!");
        all_ok &= pass3;

        cudaGraphExecDestroy(exec);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_base);
        lora.free_dev();
        cudaFree(dst.d_output_query);
        for (int l : {L_test_local, L_test_global}) {
            cudaFree(dst.d_router_w[l]);
            cudaFree(dst.d_router_bias[l]);
            cudaFree(dst.d_attn_q[l]);
            cudaFree(dst.d_mlp_q[l]);
        }
        std::remove(p_v1.c_str());
        std::remove(p_v2.c_str());
    }

    cudaStreamDestroy(st);
    cublasDestroy(cublas);
    printf("\n=== test_lora_adapter: %s ===\n", all_ok ? "ALL TESTS PASSED!" : "FAILED!");
    return all_ok ? 0 : 1;
}
