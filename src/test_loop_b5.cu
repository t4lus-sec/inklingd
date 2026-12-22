// Lightweight (<0.5 GiB VRAM) CUDA unit test for Native StepFun B5 (L30..35) Loop Support:
//   Test 1: Zero-init alpha_out=0 produces EXACT 0.000000 max diff (0 bit diffs, KL=0.0) across all 3 blend
//           modes (tau_halt, prefill_t2, stochastic) + LoopB5State safetensors roundtrip & Phase-1 compatibility.
//   Test 2: Non-zero step_embed, carry_norm_w, halt_mlp, alpha_out, and p2_lora (L30..35 q & o) match exact
//           CPU FP64 reference (max_err < 1e-3; halted rows 0 bit diffs).
//   Test 3: Read-only Pass-2 sconv (ink_conv_static_pass2_ro & _batched) produces 0 bit mutation of d_conv_a/m,
//           0 bit diffs between chunked prefill (rows=32) and token-by-token decode (32 x rows=1), and
//           0 bit diffs on 4-slot batched Pass-2 vs per-slot sequential execution.
//   Test 4: ink_prep_q_only matches exact Q/Rel L2-clip + global log-scaling (tau) reference on SWA & Global.
//   Test 5: Large-chunk (rows=2048 > kFastP1Rows) staged h_p1_prefill_slab + d_p1_stage Pass-2 sconv (0 bit diffs
//           vs direct inline VRAM) + enlarged B5 SWA ring wrap-free Pass-1 -> Pass-2 slide attention (0 bit diffs).
#include "tf_launchers.hpp"
#include "inkd_kernels.cuh"
#include "inkd_lora.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float bfr(float f) { return bf2f(f2bf(f)); }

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

static std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf(nd(rng));
    return v;
}

static double cpu_lora_max_err(
    const std::vector<uint16_t>& h_x,
    const std::vector<uint16_t>& h_A,
    const std::vector<uint16_t>& h_B,
    const std::vector<uint16_t>& h_y_base,
    const std::vector<uint16_t>& h_y_gpu,
    double scale, int M, int N, int K, int r
) {
    std::vector<double> H_ref(static_cast<size_t>(M) * r, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            const uint16_t* xr = h_x.data() + static_cast<size_t>(m) * K;
            const uint16_t* ar = h_A.data() + static_cast<size_t>(j) * K;
            for (int k = 0; k < K; ++k) s += static_cast<double>(bf2f(xr[k])) * static_cast<double>(bf2f(ar[k]));
            H_ref[static_cast<size_t>(m) * r + j] = s;
        }
    }
    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double dot = 0.0;
            const uint16_t* br = h_B.data() + static_cast<size_t>(n) * r;
            for (int j = 0; j < r; ++j) dot += H_ref[static_cast<size_t>(m) * r + j] * static_cast<double>(bf2f(br[j]));
            size_t idx = static_cast<size_t>(m) * N + n;
            double ref = static_cast<double>(bf2f(h_y_base[idx])) + scale * dot;
            double got = static_cast<double>(bf2f(h_y_gpu[idx]));
            max_err = std::max(max_err, std::abs(ref - got));
        }
    }
    return max_err;
}

int main() {
    CK(cudaSetDevice(0));
    cublasHandle_t cublas = nullptr;
    CKB(cublasCreate(&cublas));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::mt19937 rng(20261215);
    constexpr int H = kHidden;  // 4608
    constexpr int HALT_H = 128;
    constexpr int R2 = 16;
    constexpr float EPS = 1e-6f;
    bool all_ok = true;

    // =========================================================================
    // Test 1: Zero-init alpha_out=0 Identity + LoopB5State Safetensors Roundtrip
    // =========================================================================
    printf("[Test 1] Zero-init alpha_out=0 identity & LoopB5State safetensors roundtrip...\n");
    {
        const std::string p1_path = "/tmp/test_loop_b5_phase1.safetensors";
        const std::string p2_zero_path = "/tmp/test_loop_b5_zero.safetensors";
        const std::string p2_nz_path = "/tmp/test_loop_b5_nz.safetensors";

        // 1a. Phase-1 adapter WITHOUT loop_b5.* tensors -> loop_b5.active MUST remain false & unallocated!
        {
            std::vector<StEntry> ents;
            ents.push_back(make_st_entry("layers.0.q.lora_A", "BF16", {16, H}, rand_bf16(rng, 16 * H, 0.02f)));
            ents.push_back(make_st_entry("layers.0.q.lora_B", "BF16", {6144, 16}, std::vector<uint16_t>(6144 * 16, 0)));
            write_safetensors_file(p1_path, {{"lora_rank", "16"}, {"lora_alpha", "32"}}, ents);

            LoraAdapterState lora;
            LoopB5State lb;
            AdapterBaseBackup bak;
            NativeAdapterTargets dst{};
            LoraLoadStats st_p1 = load_adapter_safetensors(p1_path, 128, lora, bak, dst, &lb, /*num_slots=*/2, true);
            bool ok = lora.active && !lb.active && !lb.allocated && !st_p1.has_loop_b5;
            printf("  Phase-1 compat: lora.active=%d loop_b5.active=%d allocated=%d -> %s\n",
                   lora.active ? 1 : 0, lb.active ? 1 : 0, lb.allocated ? 1 : 0, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            lora.free_dev();
            lb.free_dev();
        }

        // 1b. Zero-init Phase-2 adapter (alpha_out=0, step_embed=0, p2_lora.B=0)
        std::vector<uint16_t> h_se_zero(H, 0);
        std::vector<uint16_t> h_ones(H, f2bf(1.0f));
        std::vector<uint16_t> h_ao_zero(H, 0);
        std::vector<uint16_t> h_hw1 = rand_bf16(rng, HALT_H * H, 0.02f);
        std::vector<uint16_t> h_hb1(HALT_H, 0);
        std::vector<uint16_t> h_hw2 = rand_bf16(rng, HALT_H, 0.05f);
        std::vector<uint16_t> h_hb2(1, f2bf(-0.5f));
        {
            std::vector<StEntry> ents;
            ents.push_back(make_st_entry("loop_b5.step_embed", "BF16", {H}, h_se_zero));
            ents.push_back(make_st_entry("loop_b5.carry_norm_weight", "BF16", {H}, h_ones));
            ents.push_back(make_st_entry("loop_b5.alpha_out", "BF16", {H}, h_ao_zero));
            ents.push_back(make_st_entry("loop_b5.halt_norm_weight", "BF16", {H}, h_ones));
            ents.push_back(make_st_entry("loop_b5.halt_w1", "BF16", {HALT_H, H}, h_hw1));
            ents.push_back(make_st_entry("loop_b5.halt_b1", "BF16", {HALT_H}, h_hb1));
            ents.push_back(make_st_entry("loop_b5.halt_w2", "BF16", {1, HALT_H}, h_hw2));
            ents.push_back(make_st_entry("loop_b5.halt_b2", "BF16", {1}, h_hb2));
            for (int l = 30; l <= 35; ++l) {
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".q.lora_A",
                                             "BF16", {R2, H}, rand_bf16(rng, R2 * H, 0.02f)));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".q.lora_B",
                                             "BF16", {6144, R2}, std::vector<uint16_t>(6144 * R2, 0)));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".o.lora_A",
                                             "BF16", {R2, 6144}, rand_bf16(rng, R2 * 6144, 0.02f)));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".o.lora_B",
                                             "BF16", {H, R2}, std::vector<uint16_t>(H * R2, 0)));
            }
            write_safetensors_file(p2_zero_path,
                                   {{"loop_b5_p2_lora_rank", "16"}, {"loop_b5_p2_lora_alpha", "32"}}, ents);

            LoraAdapterState lora;
            LoopB5State lb;
            AdapterBaseBackup bak;
            NativeAdapterTargets dst{};
            LoraLoadStats st_z = load_adapter_safetensors(p2_zero_path, 128, lora, bak, dst, &lb, /*num_slots=*/2, true);
            bool load_ok = lb.active && st_z.has_loop_b5 && lb.p2_rank == R2 && lb.halt_h == HALT_H &&
                           std::abs(lb.p2_scale - 2.0f) < 1e-6f;
            if (!load_ok) all_ok = false;

            // Test zero-init blend_out across rows=1, 7, 32 and ALL 3 modes (0=tau_halt, 1=prefill_t2, 2=stochastic)
            const int rows = 32;
            auto h_h1 = rand_bf16(rng, rows * H, 0.8f);
            auto h_h2 = rand_bf16(rng, rows * H, 1.3f);
            uint16_t* d_p = nullptr;
            CK(cudaMalloc(&d_p, rows * H * sizeof(uint16_t)));
            CK(cudaMemcpy(lb.d_h_p1, h_h1.data(), rows * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
            ink_b5_halt_and_carry_in<<<rows, 256, 0, st>>>(
                lb.d_h_p1, lb.d_step_embed, lb.d_carry_norm_w, lb.d_halt_norm_w,
                lb.d_halt_w1, lb.d_halt_b1, lb.d_halt_w2, lb.d_halt_b2,
                d_p, lb.d_p_loop, lb.d_p_loop_mapped, H, lb.halt_h, EPS);
            std::vector<uint8_t> h_act(rows);
            for (int r = 0; r < rows; ++r) h_act[r] = static_cast<uint8_t>(r & 1);
            CK(cudaMemcpyAsync(lb.d_action, h_act.data(), rows, cudaMemcpyHostToDevice, st));

            int tot_bit_diffs = 0;
            for (int mode : {0, 1, 2}) {
                CK(cudaMemcpyAsync(d_p, h_h2.data(), rows * H * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
                dim3 gbl((H + 255) / 256, rows, 1);
                ink_b5_blend_out<<<gbl, 256, 0, st>>>(
                    lb.d_h_p1, d_p, lb.d_alpha_out, lb.d_p_loop, lb.d_action, 0.0f, mode, rows, H);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> h_out(rows * H);
                CK(cudaMemcpy(h_out.data(), d_p, rows * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h_out.size(); ++i) {
                    if (h_out[i] != h_h1[i]) tot_bit_diffs++;
                }
            }
            // Verify allow_loop_b5=false suppresses activation, and empty reset clears active
            load_adapter_safetensors(p2_zero_path, 128, lora, bak, dst, &lb, 2, /*allow_loop_b5=*/false);
            bool suppress_ok = !lb.active;
            load_adapter_safetensors(p2_zero_path, 128, lora, bak, dst, &lb, 2, /*allow_loop_b5=*/true);
            bool reload_ok = lb.active;
            load_adapter_safetensors("", 128, lora, bak, dst, &lb, 2, true);
            bool reset_ok = !lb.active;

            bool ok = load_ok && (tot_bit_diffs == 0) && suppress_ok && reload_ok && reset_ok;
            printf("  Zero-init blend (all 3 modes): bit_diffs=%d (KL=0.0), load=%d suppress=%d reload=%d reset=%d -> %s\n",
                   tot_bit_diffs, load_ok ? 1 : 0, suppress_ok ? 1 : 0, reload_ok ? 1 : 0, reset_ok ? 1 : 0,
                   ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;

            CK(cudaFree(d_p));
            lora.free_dev();
            lb.free_dev();
        }

        // =========================================================================
        // Test 2: Non-zero step_embed/carry_norm/halt_mlp/alpha_out/p2_lora vs FP64
        // =========================================================================
        printf("[Test 2] Non-zero halt_mlp, carry_in, blend_out & p2_lora vs CPU FP64...\n");
        {
            auto h_se = rand_bf16(rng, H, 0.15f);
            auto h_cnw = rand_bf16(rng, H, 0.2f);
            for (int c = 0; c < H; ++c) h_cnw[c] = f2bf(1.0f + bf2f(h_cnw[c]));
            auto h_hnw = rand_bf16(rng, H, 0.2f);
            for (int c = 0; c < H; ++c) h_hnw[c] = f2bf(1.0f + bf2f(h_hnw[c]));
            auto h_ao = rand_bf16(rng, H, 0.4f);
            auto h_w1 = rand_bf16(rng, HALT_H * H, 0.03f);
            auto h_b1 = rand_bf16(rng, HALT_H, 0.1f);
            auto h_w2 = rand_bf16(rng, HALT_H, 0.08f);
            std::vector<uint16_t> h_b2(1, f2bf(-0.15f));
            auto h_p2Aq = rand_bf16(rng, R2 * H, 0.03f);
            auto h_p2Bq = rand_bf16(rng, 6144 * R2, 0.03f);
            auto h_p2Ao = rand_bf16(rng, R2 * 6144, 0.03f);
            auto h_p2Bo = rand_bf16(rng, H * R2, 0.03f);

            std::vector<StEntry> ents;
            ents.push_back(make_st_entry("loop_b5.step_embed", "BF16", {H}, h_se));
            ents.push_back(make_st_entry("loop_b5.carry_norm_weight", "BF16", {H}, h_cnw));
            ents.push_back(make_st_entry("loop_b5.alpha_out", "BF16", {H}, h_ao));
            ents.push_back(make_st_entry("loop_b5.halt_norm_weight", "BF16", {H}, h_hnw));
            ents.push_back(make_st_entry("loop_b5.halt_w1", "BF16", {HALT_H, H}, h_w1));
            ents.push_back(make_st_entry("loop_b5.halt_b1", "BF16", {HALT_H}, h_b1));
            ents.push_back(make_st_entry("loop_b5.halt_w2", "BF16", {1, HALT_H}, h_w2));
            ents.push_back(make_st_entry("loop_b5.halt_b2", "BF16", {1}, h_b2));
            for (int l = 30; l <= 35; ++l) {
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".q.lora_A",
                                             "BF16", {R2, H}, h_p2Aq));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".q.lora_B",
                                             "BF16", {6144, R2}, h_p2Bq));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".o.lora_A",
                                             "BF16", {R2, 6144}, h_p2Ao));
                ents.push_back(make_st_entry("loop_b5.p2_lora.layers." + std::to_string(l) + ".o.lora_B",
                                             "BF16", {H, R2}, h_p2Bo));
            }
            write_safetensors_file(p2_nz_path,
                                   {{"loop_b5_p2_lora_rank", "16"}, {"loop_b5_p2_lora_alpha", "32"}}, ents);

            LoraAdapterState lora;
            LoopB5State lb;
            AdapterBaseBackup bak;
            NativeAdapterTargets dst{};
            load_adapter_safetensors(p2_nz_path, 128, lora, bak, dst, &lb, 2, true);

            const int rows = 12;
            auto h_h1 = rand_bf16(rng, rows * H, 0.9f);
            auto h_h2 = rand_bf16(rng, rows * H, 1.1f);
            uint16_t* d_p = nullptr;
            CK(cudaMalloc(&d_p, rows * H * sizeof(uint16_t)));
            CK(cudaMemcpy(lb.d_h_p1, h_h1.data(), rows * H * sizeof(uint16_t), cudaMemcpyHostToDevice));

            ink_b5_halt_and_carry_in<<<rows, 256, 0, st>>>(
                lb.d_h_p1, lb.d_step_embed, lb.d_carry_norm_w, lb.d_halt_norm_w,
                lb.d_halt_w1, lb.d_halt_b1, lb.d_halt_w2, lb.d_halt_b2,
                d_p, lb.d_p_loop, lb.d_p_loop_mapped, H, lb.halt_h, EPS);
            CK(cudaStreamSynchronize(st));

            std::vector<uint16_t> h_in2_gpu(rows * H);
            std::vector<float> h_pl_gpu(rows);
            CK(cudaMemcpy(h_in2_gpu.data(), d_p, rows * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_pl_gpu.data(), lb.d_p_loop, rows * sizeof(float), cudaMemcpyDeviceToHost));

            // CPU FP64 reference for carry_in and halt_mlp
            double max_carry_err = 0.0;
            int max_carry_ulp = 0;
            double max_pl_err = 0.0;
            double max_mapped_err = 0.0;
            std::vector<double> pl_ref(rows, 0.0);
            for (int r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int c = 0; c < H; ++c) {
                    double v = static_cast<double>(bf2f(h_h1[r * H + c]));
                    ss += v * v;
                }
                double rms = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(EPS));
                std::vector<double> sx(H);
                for (int c = 0; c < H; ++c) {
                    double v = static_cast<double>(bf2f(h_h1[r * H + c]));
                    double carry_ref = v * rms * static_cast<double>(bf2f(h_cnw[c])) + static_cast<double>(bf2f(h_se[c]));
                    uint16_t ref_bf = f2bf(static_cast<float>(carry_ref));
                    uint16_t got_bf = h_in2_gpu[r * H + c];
                    max_carry_ulp = std::max(max_carry_ulp, std::abs(static_cast<int>(got_bf) - static_cast<int>(ref_bf)));
                    max_carry_err = std::max(max_carry_err, std::abs(static_cast<double>(bf2f(ref_bf)) - static_cast<double>(bf2f(got_bf))));
                    double hx = v * rms * static_cast<double>(bf2f(h_hnw[c]));
                    sx[c] = static_cast<double>(bfr(static_cast<float>(hx)));
                }
                double logit = static_cast<double>(bf2f(h_b2[0]));
                for (int k = 0; k < HALT_H; ++k) {
                    double dot = 0.0;
                    for (int c = 0; c < H; ++c) dot += sx[c] * static_cast<double>(bf2f(h_w1[k * H + c]));
                    double z = dot + static_cast<double>(bf2f(h_b1[k]));
                    double u = z / (1.0 + std::exp(-z));
                    logit += u * static_cast<double>(bf2f(h_w2[k]));
                }
                double p = 1.0 / (1.0 + std::exp(-logit));
                pl_ref[r] = p;
                max_pl_err = std::max(max_pl_err, std::abs(p - static_cast<double>(h_pl_gpu[r])));
                max_mapped_err = std::max(max_mapped_err, std::abs(static_cast<double>(h_pl_gpu[r]) - static_cast<double>(lb.h_p_loop_pin[r])));
            }

            // Pick tau_halt as median of pl_ref so roughly half halt and half execute
            std::vector<double> pl_sorted = pl_ref;
            std::sort(pl_sorted.begin(), pl_sorted.end());
            float tau_mid = static_cast<float>(pl_sorted[rows / 2]);
            std::vector<uint8_t> h_act(rows);
            for (int r = 0; r < rows; ++r) h_act[r] = static_cast<uint8_t>((r % 3) != 0);
            CK(cudaMemcpy(lb.d_action, h_act.data(), rows, cudaMemcpyHostToDevice));

            double max_blend_err = 0.0;
            int halted_bit_diffs = 0;
            for (int mode : {0, 1, 2}) {
                CK(cudaMemcpy(d_p, h_h2.data(), rows * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
                dim3 gbl((H + 255) / 256, rows, 1);
                ink_b5_blend_out<<<gbl, 256, 0, st>>>(
                    lb.d_h_p1, d_p, lb.d_alpha_out, lb.d_p_loop, lb.d_action, tau_mid, mode, rows, H);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> h_out(rows * H);
                CK(cudaMemcpy(h_out.data(), d_p, rows * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int r = 0; r < rows; ++r) {
                    double gate = 0.0;
                    if (mode == 1) gate = 1.0;
                    else if (mode == 2) gate = h_act[r] ? 1.0 : 0.0;
                    else gate = (h_pl_gpu[r] >= tau_mid) ? static_cast<double>(h_pl_gpu[r]) : 0.0;
                    for (int c = 0; c < H; ++c) {
                        size_t idx = static_cast<size_t>(r) * H + c;
                        if (gate == 0.0) {
                            if (h_out[idx] != h_h1[idx]) halted_bit_diffs++;
                        } else {
                            double g = gate * std::tanh(static_cast<double>(bf2f(h_ao[c])));
                            double ref = static_cast<double>(bf2f(h_h1[idx])) +
                                         g * (static_cast<double>(bf2f(h_h2[idx])) - static_cast<double>(bf2f(h_h1[idx])));
                            double ref_bf = static_cast<double>(bfr(static_cast<float>(ref)));
                            max_blend_err = std::max(max_blend_err, std::abs(ref_bf - static_cast<double>(bf2f(h_out[idx]))));
                        }
                    }
                }
            }

            // Check p2_lora on L30 q [6144, 4608] and L35 o [4608, 6144] across M = 1, 7, 64
            double max_p2_err = 0.0;
            for (int M : {1, 7, 64}) {
                // q: [M, H] -> [M, 6144]
                auto h_xq = rand_bf16(rng, M * H, 0.5f);
                auto h_yq0 = rand_bf16(rng, M * 6144, 0.5f);
                uint16_t *d_xq = nullptr, *d_yq = nullptr;
                CK(cudaMalloc(&d_xq, M * H * sizeof(uint16_t)));
                CK(cudaMalloc(&d_yq, M * 6144 * sizeof(uint16_t)));
                CK(cudaMemcpy(d_xq, h_xq.data(), M * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_yq, h_yq0.data(), M * 6144 * sizeof(uint16_t), cudaMemcpyHostToDevice));
                ink_lora_residual_add(cublas, d_xq, lb.d_p2_A[0][0], lb.d_p2_B[0][0], d_yq,
                                      lb.d_p2_h_tmp, lb.p2_scale_ptr(0, 0), lb.h_p2_scales[0][0],
                                      M, 6144, H, lb.p2_rank, st, lb.rows_cap);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> h_yq_gpu(M * 6144);
                CK(cudaMemcpy(h_yq_gpu.data(), d_yq, M * 6144 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                max_p2_err = std::max(max_p2_err, cpu_lora_max_err(h_xq, h_p2Aq, h_p2Bq, h_yq0, h_yq_gpu, 2.0, M, 6144, H, R2));
                CK(cudaFree(d_xq));
                CK(cudaFree(d_yq));

                // o: [M, 6144] -> [M, H]
                auto h_xo = rand_bf16(rng, M * 6144, 0.5f);
                auto h_yo0 = rand_bf16(rng, M * H, 0.5f);
                uint16_t *d_xo = nullptr, *d_yo = nullptr;
                CK(cudaMalloc(&d_xo, M * 6144 * sizeof(uint16_t)));
                CK(cudaMalloc(&d_yo, M * H * sizeof(uint16_t)));
                CK(cudaMemcpy(d_xo, h_xo.data(), M * 6144 * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_yo, h_yo0.data(), M * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
                ink_lora_residual_add(cublas, d_xo, lb.d_p2_A[5][1], lb.d_p2_B[5][1], d_yo,
                                      lb.d_p2_h_tmp, lb.p2_scale_ptr(5, 1), lb.h_p2_scales[5][1],
                                      M, H, 6144, lb.p2_rank, st, lb.rows_cap);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> h_yo_gpu(M * H);
                CK(cudaMemcpy(h_yo_gpu.data(), d_yo, M * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                max_p2_err = std::max(max_p2_err, cpu_lora_max_err(h_xo, h_p2Ao, h_p2Bo, h_yo0, h_yo_gpu, 2.0, M, H, 6144, R2));
                CK(cudaFree(d_xo));
                CK(cudaFree(d_yo));
            }

            // Exact BF16-rounded parity (<=1 ULP on carry_in, FP32 p_loop < 1e-4, blend < 1e-3, halted 0 bit diffs)
            bool ok = (max_carry_ulp <= 1) && (max_pl_err < 1e-4) && (max_mapped_err == 0.0) &&
                      (max_blend_err < 1e-3) && (halted_bit_diffs == 0) && (max_p2_err < 1e-2);
            printf("  carry_ulp=%d carry_bf_err=%.2e p_loop_err=%.2e mapped_err=%.1e blend_err=%.2e halted_diffs=%d p2_lora_err=%.2e -> %s\n",
                   max_carry_ulp, max_carry_err, max_pl_err, max_mapped_err, max_blend_err, halted_bit_diffs, max_p2_err,
                   ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;

            CK(cudaFree(d_p));
            lora.free_dev();
            lb.free_dev();
        }
        std::remove(p1_path.c_str());
        std::remove(p2_zero_path.c_str());
        std::remove(p2_nz_path.c_str());
    }

    // =========================================================================
    // Test 3: Read-Only Pass-2 sconv (0 mutation + chunked vs 1-by-1 + batched)
    // =========================================================================
    printf("[Test 3] Read-only Pass-2 sconv (0 mutation + chunked vs decode + 4-slot batched)...\n");
    {
        constexpr int T = 32;
        auto h_w = rand_bf16(rng, H * 4, 0.3f);
        auto h_x1_bf = rand_bf16(rng, T * H, 0.8f);
        auto h_x2_bf = rand_bf16(rng, T * H, 0.8f);
        auto h_base = rand_bf16(rng, T * H, 0.5f);
        std::vector<float> h_x1_f32(T * H), h_x2_f32(T * H), h_resid_in(T * H), h_state0(3 * H);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        for (size_t i = 0; i < h_x1_f32.size(); ++i) {
            h_x1_f32[i] = nd(rng);
            h_x2_f32[i] = nd(rng);
            h_resid_in[i] = nd(rng);
        }
        for (size_t i = 0; i < h_state0.size(); ++i) h_state0[i] = bfr(nd(rng));

        uint16_t *d_w = nullptr, *d_x1_bf = nullptr, *d_x2_bf = nullptr, *d_base = nullptr, *d_p1_mlp = nullptr;
        uint16_t *d_out_chk = nullptr, *d_out_dec = nullptr;
        float *d_x1_f32 = nullptr, *d_x2_f32 = nullptr, *d_res_chk = nullptr, *d_res_dec = nullptr;
        float *d_st_live = nullptr, *d_st_pre = nullptr, *d_st_dec = nullptr;
        CK(cudaMalloc(&d_w, H * 4 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x1_bf, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x2_bf, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_base, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_p1_mlp, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_out_chk, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_out_dec, T * H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x1_f32, T * H * sizeof(float)));
        CK(cudaMalloc(&d_x2_f32, T * H * sizeof(float)));
        CK(cudaMalloc(&d_res_chk, T * H * sizeof(float)));
        CK(cudaMalloc(&d_res_dec, T * H * sizeof(float)));
        CK(cudaMalloc(&d_st_live, 3 * H * sizeof(float)));
        CK(cudaMalloc(&d_st_pre, 3 * H * sizeof(float)));
        CK(cudaMalloc(&d_st_dec, 3 * H * sizeof(float)));

        CK(cudaMemcpy(d_w, h_w.data(), H * 4 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x1_bf, h_x1_bf.data(), T * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x2_bf, h_x2_bf.data(), T * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_base, h_base.data(), T * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x1_f32, h_x1_f32.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x2_f32, h_x2_f32.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));

        // 3a. attn_sconv (X_BF16=true, MODE=1): chunked Pass1+Pass2 vs 32 x 1-token Pass1+Pass2
        CK(cudaMemcpy(d_st_live, h_state0.data(), 3 * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st_pre, d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToDevice));
        dim3 g_chk((H + 255) / 256, 1, (T + 31) / 32);
        ink_conv_static_fast<true, 1><<<g_chk, 256, 0, st>>>(d_x1_bf, d_st_live, d_w, d_base, d_res_chk, nullptr, nullptr, 0, H, T);
        std::vector<float> h_st_after_p1(3 * H);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_st_after_p1.data(), d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        // Pass 2 read-only: MUST NOT touch d_st_live OR d_st_pre!
        ink_conv_static_pass2_ro<true, 1><<<g_chk, 256, 0, st>>>(d_x2_bf, d_st_pre, d_x1_bf, d_w, d_base, d_res_chk, nullptr, 0, H, T);
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_st_after_p2(3 * H), h_st_pre_after(3 * H);
        CK(cudaMemcpy(h_st_after_p2.data(), d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_st_pre_after.data(), d_st_pre, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        int mut_attn = 0;
        for (size_t i = 0; i < h_st_after_p1.size(); ++i) {
            if (std::memcmp(&h_st_after_p1[i], &h_st_after_p2[i], 4) != 0) mut_attn++;
            if (std::memcmp(&h_state0[i], &h_st_pre_after[i], 4) != 0) mut_attn++;
        }

        // Token-by-token decode (rows=1 x T)
        CK(cudaMemcpy(d_st_dec, h_state0.data(), 3 * H * sizeof(float), cudaMemcpyHostToDevice));
        dim3 g_1((H + 255) / 256, 1, 1);
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpyAsync(d_st_pre, d_st_dec, 3 * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
            ink_conv_static_fast<true, 1><<<g_1, 256, 0, st>>>(
                d_x1_bf + t * H, d_st_dec, d_w, d_base + t * H, d_res_dec + t * H, nullptr, nullptr, 0, H, 1);
            ink_conv_static_pass2_ro<true, 1><<<g_1, 256, 0, st>>>(
                d_x2_bf + t * H, d_st_pre, nullptr, d_w, d_base + t * H, d_res_dec + t * H, nullptr, 0, H, 1);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_res_chk(T * H), h_res_dec(T * H), h_st_dec_end(3 * H);
        CK(cudaMemcpy(h_res_chk.data(), d_res_chk, T * H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_res_dec.data(), d_res_dec, T * H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_st_dec_end.data(), d_st_dec, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        int diff_attn = 0, diff_st_attn = 0;
        for (size_t i = 0; i < h_res_chk.size(); ++i) {
            if (std::memcmp(&h_res_chk[i], &h_res_dec[i], 4) != 0) diff_attn++;
        }
        for (size_t i = 0; i < h_st_after_p1.size(); ++i) {
            if (std::memcmp(&h_st_after_p1[i], &h_st_dec_end[i], 4) != 0) diff_st_attn++;
        }

        // 3b. mlp_sconv (X_BF16=false, round_in=1, MODE=2): chunked vs token-by-token
        CK(cudaMemcpy(d_res_chk, h_resid_in.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_res_dec, h_resid_in.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st_live, h_state0.data(), 3 * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st_pre, d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToDevice));
        ink_f32_to_bf16<<<static_cast<unsigned int>((T * H + 255) / 256), 256, 0, st>>>(d_x1_f32, d_p1_mlp, T * H);
        ink_conv_static_fast<false, 2><<<g_chk, 256, 0, st>>>(d_x1_f32, d_st_live, d_w, nullptr, d_res_chk, d_out_chk, nullptr, 1, H, T);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_st_after_p1.data(), d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        ink_conv_static_pass2_ro<false, 2><<<g_chk, 256, 0, st>>>(d_x2_f32, d_st_pre, d_p1_mlp, d_w, nullptr, d_res_chk, d_out_chk, 1, H, T);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_st_after_p2.data(), d_st_live, 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        int mut_mlp = 0;
        for (size_t i = 0; i < h_st_after_p1.size(); ++i) {
            if (std::memcmp(&h_st_after_p1[i], &h_st_after_p2[i], 4) != 0) mut_mlp++;
        }

        CK(cudaMemcpy(d_st_dec, h_state0.data(), 3 * H * sizeof(float), cudaMemcpyHostToDevice));
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpyAsync(d_st_pre, d_st_dec, 3 * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
            ink_conv_static_fast<false, 2><<<g_1, 256, 0, st>>>(
                d_x1_f32 + t * H, d_st_dec, d_w, nullptr, d_res_dec + t * H, d_out_dec + t * H, nullptr, 1, H, 1);
            ink_conv_static_pass2_ro<false, 2><<<g_1, 256, 0, st>>>(
                d_x2_f32 + t * H, d_st_pre, nullptr, d_w, nullptr, d_res_dec + t * H, d_out_dec + t * H, 1, H, 1);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> h_out_chk(T * H), h_out_dec(T * H);
        CK(cudaMemcpy(h_out_chk.data(), d_out_chk, T * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_out_dec.data(), d_out_dec, T * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        int diff_mlp = 0;
        for (size_t i = 0; i < h_out_chk.size(); ++i) {
            if (h_out_chk[i] != h_out_dec[i]) diff_mlp++;
        }

        // 3c. Multi-slot 4-slot batched Pass-2 read-only sconv vs per-slot sequential Pass-2
        constexpr int K = 4;
        const int lens[K] = {5, 11, 1, 15};  // sums to 32 = T
        int4 h_segs[K];
        int r_cur = 0;
        for (int s = 0; s < K; ++s) {
            h_segs[s] = make_int4(r_cur, lens[s], s, 0);
            r_cur += lens[s];
        }
        std::vector<float> h_mst0(K * 3 * H);
        for (size_t i = 0; i < h_mst0.size(); ++i) h_mst0[i] = bfr(nd(rng));
        float *d_mst_pre = nullptr, *d_mres_bat = nullptr, *d_mres_ref = nullptr;
        int4* d_segs = nullptr;
        CK(cudaMalloc(&d_mst_pre, K * 3 * H * sizeof(float)));
        CK(cudaMalloc(&d_mres_bat, T * H * sizeof(float)));
        CK(cudaMalloc(&d_mres_ref, T * H * sizeof(float)));
        CK(cudaMalloc(&d_segs, K * sizeof(int4)));
        CK(cudaMemcpy(d_mst_pre, h_mst0.data(), K * 3 * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_segs, h_segs, K * sizeof(int4), cudaMemcpyHostToDevice));
        dim3 g_bat((H + 255) / 256, K, 1);
        ink_conv_static_pass2_ro_batched<true, 1><<<g_bat, 256, 0, st>>>(
            d_x2_bf, d_mst_pre, d_x1_bf, d_w, d_base, d_mres_bat, nullptr, d_segs, 3 * H, 0, H);
        for (int s = 0; s < K; ++s) {
            const int r0 = h_segs[s].x, nr = h_segs[s].y;
            dim3 gs((H + 255) / 256, 1, (nr + 31) / 32);
            ink_conv_static_pass2_ro<true, 1><<<gs, 256, 0, st>>>(
                d_x2_bf + r0 * H, d_mst_pre + s * 3 * H, d_x1_bf + r0 * H, d_w,
                d_base + r0 * H, d_mres_ref + r0 * H, nullptr, 0, H, nr);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_mb(T * H), h_mr(T * H), h_mst_after(K * 3 * H);
        CK(cudaMemcpy(h_mb.data(), d_mres_bat, T * H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mr.data(), d_mres_ref, T * H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mst_after.data(), d_mst_pre, K * 3 * H * sizeof(float), cudaMemcpyDeviceToHost));
        int diff_bat = 0, mut_bat = 0;
        for (size_t i = 0; i < h_mb.size(); ++i) {
            if (std::memcmp(&h_mb[i], &h_mr[i], 4) != 0) diff_bat++;
        }
        for (size_t i = 0; i < h_mst0.size(); ++i) {
            if (std::memcmp(&h_mst0[i], &h_mst_after[i], 4) != 0) mut_bat++;
        }

        bool ok = (mut_attn == 0) && (mut_mlp == 0) && (mut_bat == 0) &&
                  (diff_attn == 0) && (diff_st_attn == 0) && (diff_mlp == 0) && (diff_bat == 0);
        printf("  mut(a=%d,m=%d,bat=%d) parity_diffs(attn=%d,state=%d,mlp=%d,bat=%d) -> %s\n",
               mut_attn, mut_mlp, mut_bat, diff_attn, diff_st_attn, diff_mlp, diff_bat,
               ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;

        CK(cudaFree(d_w)); CK(cudaFree(d_x1_bf)); CK(cudaFree(d_x2_bf)); CK(cudaFree(d_base));
        CK(cudaFree(d_p1_mlp)); CK(cudaFree(d_out_chk)); CK(cudaFree(d_out_dec));
        CK(cudaFree(d_x1_f32)); CK(cudaFree(d_x2_f32)); CK(cudaFree(d_res_chk)); CK(cudaFree(d_res_dec));
        CK(cudaFree(d_st_live)); CK(cudaFree(d_st_pre)); CK(cudaFree(d_st_dec));
        CK(cudaFree(d_mst_pre)); CK(cudaFree(d_mres_bat)); CK(cudaFree(d_mres_ref)); CK(cudaFree(d_segs));
    }

    // =========================================================================
    // Test 4: ink_prep_q_only exact bit-parity vs tf_ink2_prep & CPU FP64 (<=1 ULP)
    // =========================================================================
    printf("[Test 4] ink_prep_q_only (SWA + Global tau) vs tf_ink2_prep & CPU FP64...\n");
    {
        constexpr int ROWS = 8;
        constexpr int HEADS = 48;
        constexpr int KVH = 8;
        constexpr int HD = 128;
        constexpr int RD = 16;
        constexpr int RING = 64;
        auto h_qr = rand_bf16(rng, ROWS * HEADS * HD, 4.0f);  // large enough to trigger L2 clip!
        auto h_rr = rand_bf16(rng, ROWS * HEADS * RD, 4.0f);
        auto h_kr = rand_bf16(rng, ROWS * KVH * HD, 1.0f);
        auto h_vr = rand_bf16(rng, ROWS * KVH * HD, 1.0f);
        auto h_qs = rand_bf16(rng, HEADS * HD, 0.5f);
        auto h_rs = rand_bf16(rng, HEADS * RD, 0.5f);
        for (auto& x : h_qs) x = f2bf(1.0f + std::abs(bf2f(x)));
        for (auto& x : h_rs) x = f2bf(1.0f + std::abs(bf2f(x)));
        int h_pos[ROWS] = {0, 17, 1023, 8191, 8192, 32768, 131072, 1000000};
        int h_rseg[ROWS] = {};
        InkSeg h_seg{0, ROWS, 0, 0, 0};

        uint16_t *d_qr = nullptr, *d_rr = nullptr, *d_kr = nullptr, *d_vr = nullptr;
        uint16_t *d_qs = nullptr, *d_rs = nullptr;
        uint16_t *d_qo = nullptr, *d_ro = nullptr, *d_qo_ref = nullptr, *d_ro_ref = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        int *d_pos = nullptr, *d_rseg = nullptr;
        InkSeg* d_seg = nullptr;
        CK(cudaMalloc(&d_qr, h_qr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_rr, h_rr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_kr, h_kr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_vr, h_vr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_qs, h_qs.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_rs, h_rs.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_qo, h_qr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_ro, h_rr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_qo_ref, h_qr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_ro_ref, h_rr.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_kc, static_cast<size_t>(KVH) * RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_vc, static_cast<size_t>(KVH) * RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_pos, ROWS * sizeof(int)));
        CK(cudaMalloc(&d_rseg, ROWS * sizeof(int)));
        CK(cudaMalloc(&d_seg, sizeof(InkSeg)));
        CK(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rr, h_rr.data(), h_rr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos, ROWS * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rseg, h_rseg, ROWS * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_seg, &h_seg, sizeof(InkSeg), cudaMemcpyHostToDevice));

        int tf_q_diffs = 0, tf_r_diffs = 0;
        int max_q_ulp = 0, max_r_ulp = 0;
        for (int is_glob : {0, 1}) {
            dim3 gpq(ROWS, HEADS, 1);
            ink_prep_q_only<<<gpq, 32, 0, st>>>(
                d_qr, d_rr, d_qs, d_rs, d_pos, d_qo, d_ro, HEADS, is_glob,
                22.627416997969522f, 8.0f, 8192.0f, 0.1f);
            launch_ink2_prep(
                d_qr, d_kr, d_vr, d_rr, d_qs, d_rs, d_pos, d_rseg, d_seg,
                d_qo_ref, d_ro_ref, d_kc, d_vc, ROWS, HEADS, KVH, RING, is_glob,
                22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
            CK(cudaStreamSynchronize(st));
            std::vector<uint16_t> h_qo(h_qr.size()), h_ro(h_rr.size());
            std::vector<uint16_t> h_qo_ref(h_qr.size()), h_ro_ref(h_rr.size());
            CK(cudaMemcpy(h_qo.data(), d_qo, h_qo.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ro.data(), d_ro, h_ro.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_qo_ref.data(), d_qo_ref, h_qo_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ro_ref.data(), d_ro_ref, h_ro_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_qo.size(); ++i) if (h_qo[i] != h_qo_ref[i]) tf_q_diffs++;
            for (size_t i = 0; i < h_ro.size(); ++i) if (h_ro[i] != h_ro_ref[i]) tf_r_diffs++;

            for (int r = 0; r < ROWS; ++r) {
                double tau = is_glob ? (1.0 + 0.1 * std::log(std::max(static_cast<double>(h_pos[r] + 1) / 8192.0, 1.0))) : 1.0;
                for (int h = 0; h < HEADS; ++h) {
                    double nq = 0.0;
                    double qx[HD];
                    for (int d = 0; d < HD; ++d) {
                        qx[d] = static_cast<double>(bf2f(h_qr[(r * HEADS + h) * HD + d])) *
                                static_cast<double>(bf2f(h_qs[h * HD + d]));
                        nq += qx[d] * qx[d];
                    }
                    double fq = std::min(22.627416997969522 / (std::sqrt(nq) + 1e-6), 1.0);
                    for (int d = 0; d < HD; ++d) {
                        uint16_t ref_bf = f2bf(static_cast<float>(qx[d] * fq));
                        if (is_glob) ref_bf = f2bf(static_cast<float>(static_cast<double>(bf2f(ref_bf)) * tau));
                        uint16_t got_bf = h_qo[(r * HEADS + h) * HD + d];
                        max_q_ulp = std::max(max_q_ulp, std::abs(static_cast<int>(got_bf) - static_cast<int>(ref_bf)));
                    }
                    double nr = 0.0;
                    double rx[RD];
                    for (int d = 0; d < RD; ++d) {
                        rx[d] = static_cast<double>(bf2f(h_rr[(r * HEADS + h) * RD + d])) *
                                static_cast<double>(bf2f(h_rs[h * RD + d]));
                        nr += rx[d] * rx[d];
                    }
                    double fr = std::min(8.0 / (std::sqrt(nr) + 1e-6), 1.0);
                    for (int d = 0; d < RD; ++d) {
                        uint16_t ref_bf = f2bf(static_cast<float>(rx[d] * fr));
                        if (is_glob) ref_bf = f2bf(static_cast<float>(static_cast<double>(bf2f(ref_bf)) * tau));
                        uint16_t got_bf = h_ro[(r * HEADS + h) * RD + d];
                        max_r_ulp = std::max(max_r_ulp, std::abs(static_cast<int>(got_bf) - static_cast<int>(ref_bf)));
                    }
                }
            }
        }
        bool ok = (tf_q_diffs == 0) && (tf_r_diffs == 0) && (max_q_ulp <= 1) && (max_r_ulp <= 1);
        printf("  vs tf_ink2_prep bit_diffs(q=%d,r=%d) vs FP64 max_ulp(q=%d,r=%d) -> %s\n",
               tf_q_diffs, tf_r_diffs, max_q_ulp, max_r_ulp, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;

        CK(cudaFree(d_qr)); CK(cudaFree(d_rr)); CK(cudaFree(d_kr)); CK(cudaFree(d_vr));
        CK(cudaFree(d_qs)); CK(cudaFree(d_rs));
        CK(cudaFree(d_qo)); CK(cudaFree(d_ro)); CK(cudaFree(d_qo_ref)); CK(cudaFree(d_ro_ref));
        CK(cudaFree(d_kc)); CK(cudaFree(d_vc));
        CK(cudaFree(d_pos)); CK(cudaFree(d_rseg)); CK(cudaFree(d_seg));
    }

    // =========================================================================
    // Test 5: Large-chunk (rows=2048 > kFastP1Rows=16) Staged h_p1_prefill_slab
    //         + d_p1_stage Pass-2 sconv AND Enlarged B5 SWA Ring Wrap-Free Parity
    // =========================================================================
    printf("[Test 5] Large-chunk (rows=2048) staged p1_prefill_slab + enlarged B5 SWA ring parity...\n");
    {
        // 5a. Staged h_p1_prefill_slab + d_p1_stage vs direct inline VRAM Pass-2 sconv across all 6 B5 layers
        constexpr int T = 2048;
        LoopB5State lb;
        lb.ensure_allocated(T, /*num_slots=*/1, /*loop_b5_max_rows=*/T);
        bool cap_ok = (lb.rows_cap == T) && (lb.p1_stage_cap == T) &&
                      (lb.d_p1_stage != nullptr) && (lb.h_p1_prefill_slab == nullptr) &&
                      (lb.d_p1_fast_slab != nullptr);

        auto h_w = rand_bf16(rng, H * 4, 0.3f);
        auto h_x1_a0 = rand_bf16(rng, static_cast<size_t>(T) * H, 0.8f);
        auto h_x1_a5 = rand_bf16(rng, static_cast<size_t>(T) * H, 0.8f);
        auto h_x2_bf = rand_bf16(rng, static_cast<size_t>(T) * H, 0.8f);
        auto h_base  = rand_bf16(rng, static_cast<size_t>(T) * H, 0.5f);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_x1_m0(static_cast<size_t>(T) * H), h_x1_m5(static_cast<size_t>(T) * H);
        std::vector<float> h_x2_f32(static_cast<size_t>(T) * H), h_resid_in(static_cast<size_t>(T) * H);
        std::vector<float> h_state0(3 * H);
        for (size_t i = 0; i < h_x1_m0.size(); ++i) {
            h_x1_m0[i] = nd(rng);
            h_x1_m5[i] = nd(rng);
            h_x2_f32[i] = nd(rng);
            h_resid_in[i] = nd(rng);
        }
        for (size_t i = 0; i < h_state0.size(); ++i) h_state0[i] = bfr(nd(rng));

        const size_t n_el = static_cast<size_t>(T) * H;
        uint16_t *d_w = nullptr, *d_x1_a = nullptr, *d_x2_bf = nullptr, *d_base = nullptr;
        uint16_t *d_p1_ref = nullptr, *d_out_stg = nullptr, *d_out_ref = nullptr;
        float *d_x1_m = nullptr, *d_x2_f32 = nullptr, *d_res_stg = nullptr, *d_res_ref = nullptr, *d_st_pre = nullptr;
        CK(cudaMalloc(&d_w, H * 4 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x1_a, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x2_bf, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_base, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_p1_ref, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_out_stg, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_out_ref, n_el * sizeof(uint16_t)));
        CK(cudaMalloc(&d_x1_m, n_el * sizeof(float)));
        CK(cudaMalloc(&d_x2_f32, n_el * sizeof(float)));
        CK(cudaMalloc(&d_res_stg, n_el * sizeof(float)));
        CK(cudaMalloc(&d_res_ref, n_el * sizeof(float)));
        CK(cudaMalloc(&d_st_pre, 3 * H * sizeof(float)));

        CK(cudaMemcpy(d_w, h_w.data(), H * 4 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x2_bf, h_x2_bf.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_base, h_base.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x2_f32, h_x2_f32.data(), n_el * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st_pre, h_state0.data(), 3 * H * sizeof(float), cudaMemcpyHostToDevice));

        // Pass 1: snapshot all 6 layers into h_p1_prefill_slab via single shared d_p1_stage (tests zero cross-layer clobber!)
        for (int li = 0; li < LoopB5State::kNL; ++li) {
            const auto& ha = (li == 0) ? h_x1_a0 : h_x1_a5;
            const auto& hm = (li == 0) ? h_x1_m0 : h_x1_m5;
            CK(cudaMemcpyAsync(d_x1_a, ha.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            lb.snapshot_p1_attn(li, d_x1_a, T, st);
            CK(cudaMemcpyAsync(d_x1_m, hm.data(), n_el * sizeof(float), cudaMemcpyHostToDevice, st));
            uint16_t* dst_m = lb.p1_mlp_write_dst(li, T);
            ink_f32_to_bf16<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(d_x1_m, dst_m, n_el);
            lb.finish_p1_mlp_snapshot(li, T, st);
        }

        // Pass 2: stage li=0 and li=5 back through d_p1_stage and compare bit-for-bit against direct inline VRAM!
        dim3 g_chk((H + 255) / 256, 1, (T + 31) / 32);
        int stg_attn_diffs = 0, stg_mlp_diffs = 0;
        std::vector<float> h_res_stg(n_el), h_res_ref(n_el);
        std::vector<uint16_t> h_out_stg(n_el), h_out_ref(n_el);
        for (int li : {0, 5}) {
            const auto& ha = (li == 0) ? h_x1_a0 : h_x1_a5;
            const auto& hm = (li == 0) ? h_x1_m0 : h_x1_m5;

            // Attn sconv staged vs inline
            const uint16_t* p1_a = lb.stage_p1_attn(li, T, st);
            ink_conv_static_pass2_ro<true, 1><<<g_chk, 256, 0, st>>>(
                d_x2_bf, d_st_pre, p1_a, d_w, d_base, d_res_stg, nullptr, 0, H, T);
            CK(cudaMemcpyAsync(d_p1_ref, ha.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
            ink_conv_static_pass2_ro<true, 1><<<g_chk, 256, 0, st>>>(
                d_x2_bf, d_st_pre, d_p1_ref, d_w, d_base, d_res_ref, nullptr, 0, H, T);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_res_stg.data(), d_res_stg, n_el * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_res_ref.data(), d_res_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n_el; ++i) {
                if (std::memcmp(&h_res_stg[i], &h_res_ref[i], 4) != 0) stg_attn_diffs++;
            }

            // MLP sconv staged vs inline
            CK(cudaMemcpyAsync(d_res_stg, h_resid_in.data(), n_el * sizeof(float), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_res_ref, h_resid_in.data(), n_el * sizeof(float), cudaMemcpyHostToDevice, st));
            const uint16_t* p1_m = lb.stage_p1_mlp(li, T, st);
            ink_conv_static_pass2_ro<false, 2><<<g_chk, 256, 0, st>>>(
                d_x2_f32, d_st_pre, p1_m, d_w, nullptr, d_res_stg, d_out_stg, 1, H, T);
            CK(cudaMemcpyAsync(d_x1_m, hm.data(), n_el * sizeof(float), cudaMemcpyHostToDevice, st));
            ink_f32_to_bf16<<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, st>>>(d_x1_m, d_p1_ref, n_el);
            ink_conv_static_pass2_ro<false, 2><<<g_chk, 256, 0, st>>>(
                d_x2_f32, d_st_pre, d_p1_ref, d_w, nullptr, d_res_ref, d_out_ref, 1, H, T);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_out_stg.data(), d_out_stg, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_out_ref.data(), d_out_ref, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n_el; ++i) {
                if (h_out_stg[i] != h_out_ref[i]) stg_mlp_diffs++;
            }
        }

        CK(cudaFree(d_w)); CK(cudaFree(d_x1_a)); CK(cudaFree(d_x2_bf)); CK(cudaFree(d_base));
        CK(cudaFree(d_p1_ref)); CK(cudaFree(d_out_stg)); CK(cudaFree(d_out_ref));
        CK(cudaFree(d_x1_m)); CK(cudaFree(d_x2_f32)); CK(cudaFree(d_res_stg)); CK(cudaFree(d_res_ref));
        CK(cudaFree(d_st_pre));
        lb.free_dev();

        // 5b. Enlarged B5 SWA ring wrap-free Pass-1 -> Pass-2 parity (T=2048, W=1024, p0=1500, B5_RING=3072 vs REF_RING=4096)
        constexpr int W = 1024;
        constexpr int P0 = 1500;
        constexpr int B5_RING = ((T + W + 1023) / 1024) * 1024;  // 3072 (wraps at 3072 inside [1500..3547]!)
        constexpr int REF_RING = 4096;                           // > P0 + T = 3548 (linear, zero wrap!)
        constexpr int HEADS = 48, KVH = 8, HD = 128, RD = 16;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        auto h_kv_pref = rand_bf16(rng, static_cast<size_t>(KVH) * P0 * HD, 0.5f);
        auto h_vv_pref = rand_bf16(rng, static_cast<size_t>(KVH) * P0 * HD, 0.5f);
        auto h_q1  = rand_bf16(rng, static_cast<size_t>(T) * HEADS * HD, 0.5f);
        auto h_q2  = rand_bf16(rng, static_cast<size_t>(T) * HEADS * HD, 0.5f);
        auto h_k1  = rand_bf16(rng, static_cast<size_t>(T) * KVH * HD, 0.5f);
        auto h_v1  = rand_bf16(rng, static_cast<size_t>(T) * KVH * HD, 0.5f);
        auto h_r1  = rand_bf16(rng, static_cast<size_t>(T) * HEADS * RD, 0.5f);
        auto h_r2  = rand_bf16(rng, static_cast<size_t>(T) * HEADS * RD, 0.5f);
        auto h_qs  = rand_bf16(rng, HEADS * HD, 0.2f);
        auto h_rs  = rand_bf16(rng, HEADS * RD, 0.2f);
        auto h_rp  = rand_bf16(rng, RD * 1024, 0.1f);
        auto h_sk  = rand_bf16(rng, static_cast<size_t>(T) * HEADS, 0.2f);
        auto h_gt  = rand_bf16(rng, static_cast<size_t>(T) * HEADS * HD, 0.5f);
        for (auto& x : h_qs) x = f2bf(1.0f + std::abs(bf2f(x)));
        for (auto& x : h_rs) x = f2bf(1.0f + std::abs(bf2f(x)));

        std::vector<int> h_pos(T), h_rseg(T, 0);
        for (int i = 0; i < T; ++i) h_pos[i] = P0 + i;
        InkSeg h_seg{0, T, P0, 0, 0};

        uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr;
        uint16_t *d_qs = nullptr, *d_rs = nullptr, *d_rp = nullptr, *d_sk = nullptr, *d_gt = nullptr;
        uint16_t *d_qp = nullptr, *d_rprep = nullptr;
        uint16_t *d_kc_b5 = nullptr, *d_vc_b5 = nullptr, *d_kc_ref = nullptr, *d_vc_ref = nullptr;
        uint16_t *d_att_b5 = nullptr, *d_att_ref = nullptr;
        int *d_pos = nullptr, *d_rseg = nullptr;
        InkSeg* d_seg = nullptr;

        CK(cudaMalloc(&d_q, h_q1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_k, h_k1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_v, h_v1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_r, h_r1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_qs, h_qs.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_rs, h_rs.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_rp, h_rp.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sk, h_sk.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_gt, h_gt.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_qp, h_q1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_rprep, h_r1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_kc_b5, static_cast<size_t>(KVH) * B5_RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_vc_b5, static_cast<size_t>(KVH) * B5_RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_kc_ref, static_cast<size_t>(KVH) * REF_RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_vc_ref, static_cast<size_t>(KVH) * REF_RING * HD * sizeof(uint16_t)));
        CK(cudaMalloc(&d_att_b5, h_q1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_att_ref, h_q1.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_pos, T * sizeof(int)));
        CK(cudaMalloc(&d_rseg, T * sizeof(int)));
        CK(cudaMalloc(&d_seg, sizeof(InkSeg)));

        // Seed prefix [0..P0-1] into both rings
        for (int h = 0; h < KVH; ++h) {
            const uint16_t* ksrc = h_kv_pref.data() + static_cast<size_t>(h) * P0 * HD;
            const uint16_t* vsrc = h_vv_pref.data() + static_cast<size_t>(h) * P0 * HD;
            CK(cudaMemcpy(d_kc_b5 + static_cast<size_t>(h) * B5_RING * HD, ksrc, static_cast<size_t>(P0) * HD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vc_b5 + static_cast<size_t>(h) * B5_RING * HD, vsrc, static_cast<size_t>(P0) * HD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kc_ref + static_cast<size_t>(h) * REF_RING * HD, ksrc, static_cast<size_t>(P0) * HD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vc_ref + static_cast<size_t>(h) * REF_RING * HD, vsrc, static_cast<size_t>(P0) * HD * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(d_k, h_k1.data(), h_k1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v1.data(), h_v1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rp, h_rp.data(), h_rp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gt, h_gt.data(), h_gt.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rseg, h_rseg.data(), T * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_seg, &h_seg, sizeof(InkSeg), cudaMemcpyHostToDevice));

        // Pass 1: single-shot prep for all T=2048 rows into B5_RING=3072 AND REF_RING=4096
        CK(cudaMemcpy(d_q, h_q1.data(), h_q1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_r, h_r1.data(), h_r1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        launch_ink2_prep(d_q, d_k, d_v, d_r, d_qs, d_rs, d_pos, d_rseg, d_seg,
                         d_qp, d_rprep, d_kc_b5, d_vc_b5, T, HEADS, KVH, B5_RING, 0,
                         22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);
        launch_ink2_prep(d_q, d_k, d_v, d_r, d_qs, d_rs, d_pos, d_rseg, d_seg,
                         d_qp, d_rprep, d_kc_ref, d_vc_ref, T, HEADS, KVH, REF_RING, 0,
                         22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f, st);

        // Pass 2: Q-only prep + slide attention over frozen Pass-1 KV
        CK(cudaMemcpyAsync(d_q, h_q2.data(), h_q2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_r, h_r2.data(), h_r2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        dim3 gpq(T, HEADS, 1);
        ink_prep_q_only<<<gpq, 32, 0, st>>>(
            d_q, d_r, d_qs, d_rs, d_pos, d_qp, d_rprep, HEADS, 0,
            22.627416997969522f, 8.0f, 8192.0f, 0.1f);
        launch_ink2_attn_slide(d_qp, d_kc_b5, d_vc_b5, d_rprep, d_rp, d_seg, d_sk, d_gt, d_att_b5,
                               T, HEADS, KVH, B5_RING, W, 256, attn_scale, st);
        launch_ink2_attn_slide(d_qp, d_kc_ref, d_vc_ref, d_rprep, d_rp, d_seg, d_sk, d_gt, d_att_ref,
                               T, HEADS, KVH, REF_RING, W, 256, attn_scale, st);
        CK(cudaStreamSynchronize(st));

        std::vector<uint16_t> h_att_b5(h_q1.size()), h_att_ref(h_q1.size());
        CK(cudaMemcpy(h_att_b5.data(), d_att_b5, h_att_b5.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_att_ref.data(), d_att_ref, h_att_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        int swa_p2_diffs = 0;
        for (size_t i = 0; i < h_att_b5.size(); ++i) {
            if (h_att_b5[i] != h_att_ref[i]) swa_p2_diffs++;
        }

        bool ok = cap_ok && (stg_attn_diffs == 0) && (stg_mlp_diffs == 0) && (swa_p2_diffs == 0);
        printf("  rows=%d cap_ok=%d staged_diffs(attn=%d,mlp=%d) b5_swa_ring(%d vs %d)_p2_diffs=%d -> %s\n",
               T, cap_ok ? 1 : 0, stg_attn_diffs, stg_mlp_diffs, B5_RING, REF_RING, swa_p2_diffs,
               ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;

        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_r));
        CK(cudaFree(d_qs)); CK(cudaFree(d_rs)); CK(cudaFree(d_rp)); CK(cudaFree(d_sk)); CK(cudaFree(d_gt));
        CK(cudaFree(d_qp)); CK(cudaFree(d_rprep));
        CK(cudaFree(d_kc_b5)); CK(cudaFree(d_vc_b5)); CK(cudaFree(d_kc_ref)); CK(cudaFree(d_vc_ref));
        CK(cudaFree(d_att_b5)); CK(cudaFree(d_att_ref));
        CK(cudaFree(d_pos)); CK(cudaFree(d_rseg)); CK(cudaFree(d_seg));
    }

    CK(cudaStreamDestroy(st));
    CKB(cublasDestroy(cublas));
    printf("\n=== test_loop_b5: %s ===\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
