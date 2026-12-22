// inkd_loop_probe: Empirical AttnRes Block-Manifold & Zero-Shot T=2 Loop Window Probe for Inkling-2-Small!
#include "inkling_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace inkd;

static float bf2f(uint16_t u) {
    uint32_t x = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

static std::vector<int> parse_csv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::string s;
    std::getline(ifs, s);
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

struct LogitStats {
    double mean_kl = 0.0;
    double top1_acc = 0.0;
    double ce_ref = 0.0;
    double ce_tst = 0.0;
    double delta_ce = 0.0;
};

static LogitStats compare_seq_logits(
    const std::vector<float>& ref, const std::vector<float>& tst,
    const std::vector<int>& tokens, int n_eval, int V
) {
    // Position r in [0 .. n_eval-1] corresponds to token index `t_idx = tokens.size() - n_eval + r`,
    // predicting `tokens[t_idx + 1]` (valid for r < n_eval - 1).
    double kl_sum = 0.0, ce_r_sum = 0.0, ce_t_sum = 0.0;
    int top1_ok = 0, ce_cnt = 0;
    const int base_pos = static_cast<int>(tokens.size()) - n_eval;
    for (int r = 0; r < n_eval; ++r) {
        const float* pr = ref.data() + static_cast<size_t>(r) * V;
        const float* pt = tst.data() + static_cast<size_t>(r) * V;
        float mr = -1e30f, mt = -1e30f;
        int ir = 0, it = 0;
        for (int j = 0; j < V; ++j) {
            if (pr[j] > mr) { mr = pr[j]; ir = j; }
            if (pt[j] > mt) { mt = pt[j]; it = j; }
        }
        if (ir == it) top1_ok++;
        double sr = 0.0, st = 0.0;
        for (int j = 0; j < V; ++j) {
            sr += std::exp(static_cast<double>(pr[j] - mr));
            st += std::exp(static_cast<double>(pt[j] - mt));
        }
        double lsr = mr + std::log(sr);
        double lst = mt + std::log(st);
        double kl = 0.0;
        for (int j = 0; j < V; ++j) {
            double lpr = pr[j] - lsr;
            double lpt = pt[j] - lst;
            double p = std::exp(lpr);
            if (p > 1e-12) kl += p * (lpr - lpt);
        }
        kl_sum += kl;
        if (base_pos + r + 1 < static_cast<int>(tokens.size())) {
            int y = tokens[base_pos + r + 1];
            if (y >= 0 && y < V) {
                ce_r_sum += -(pr[y] - lsr);
                ce_t_sum += -(pt[y] - lst);
                ce_cnt++;
            }
        }
    }
    LogitStats out;
    out.mean_kl = kl_sum / n_eval;
    out.top1_acc = 100.0 * top1_ok / n_eval;
    out.ce_ref = ce_r_sum / std::max(1, ce_cnt);
    out.ce_tst = ce_t_sum / std::max(1, ce_cnt);
    out.delta_ce = out.ce_tst - out.ce_ref;
    return out;
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    cfg.model_dir = "./models/Inkling-2-Small-EXL3-2.55bpw";
    cfg.max_context = 2048;
    cfg.max_batch_rows = 1024;
    cfg.dense_fmt = DenseFormat::MXFP8;
    cfg.vram_expert_gib = 76.0;
    cfg.pinned_ram_gib = 68.0;
    cfg.load_threads = 2;
    cfg.enable_mtp = false;
    cfg.enable_graphs = false;
    cfg.hot_map_path = "";

    std::vector<std::string> prompt_files;
    int n_eval = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) prompt_files.push_back(argv[++i]);
        else if (a == "--n-eval" && i + 1 < argc) n_eval = std::stoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (a == "--vram-expert-gib" && i + 1 < argc) cfg.vram_expert_gib = std::stod(argv[++i]);
        else if (a == "--pinned-ram-gib" && i + 1 < argc) cfg.pinned_ram_gib = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cfg.load_threads = std::stoi(argv[++i]);
    }
    if (prompt_files.empty()) {
        fprintf(stderr, "Usage: inkd_loop_probe --prompt p1.csv [--prompt p2.csv ...]\n");
        return 1;
    }

    std::vector<std::vector<int>> prompts;
    for (const auto& pf : prompt_files) {
        auto ids = parse_csv(pf);
        if (ids.size() > 512) ids.resize(512);
        prompts.push_back(std::move(ids));
    }

    InklingEngine eng;
    eng.init(cfg);
    const int H = InklingEngine::H;
    const int V = InklingEngine::UNPADDED_VOCAB;

    // 1. Run Stock Baseline (T=1) & capture all 9 AttnRes block states + learned AttnRes queries!
    std::vector<std::vector<float>> ref_logits(prompts.size());
    std::vector<std::vector<uint16_t>> ref_blocks(prompts.size());
    eng.loop_probe.active = false;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        eng.probe_forward_logits(prompts[pi], n_eval, ref_logits[pi], &ref_blocks[pi]);
    }

    // Analyze 9x9 AttnRes Block Manifold Geometry (averaged over all tokens across prompts)
    const char* bnames[9] = {"Emb", "B0(0-5)", "B1(6-11)", "B2(12-17)", "B3(18-23)", "B4(24-29)", "B5(30-35)", "B6(36-41)", "B7(42-47)"};
    double cos_mat[9][9] = {};
    double rms_sum[9] = {};
    double rel_step[8] = {};
    int total_toks = 0;

    // Also compute exact learned AttnRes output_query & per-block average attention weights over b0..b8!
    std::vector<float> h_out_q(H);
    INKD_CUDA_CHECK(cudaMemcpy(h_out_q.data(), eng.d_output_query, H * sizeof(float), cudaMemcpyDeviceToHost));
    double out_w_sum[9] = {};

    // Per-block final-layer (global layer L5,11,17,23,29,35,41,47) mlp_q weights over available blocks!
    std::vector<std::vector<float>> blk_mlpq(8, std::vector<float>(H));
    for (int b = 0; b < 8; ++b) {
        INKD_CUDA_CHECK(cudaMemcpy(blk_mlpq[b].data(), eng.dense[b * 6 + 5].d_mlp_q, H * sizeof(float), cudaMemcpyDeviceToHost));
    }
    double blk_w_sum[8][9] = {};

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        int rows = static_cast<int>(prompts[pi].size());
        const auto& B = ref_blocks[pi];
        for (int r = 0; r < rows; ++r) {
            double vec[9][4608];
            double norm[9];
            for (int b = 0; b < 9; ++b) {
                const uint16_t* src = B.data() + (static_cast<size_t>(b) * rows + r) * H;
                double s2 = 0.0;
                for (int d = 0; d < H; ++d) {
                    double v = bf2f(src[d]);
                    vec[b][d] = v;
                    s2 += v * v;
                }
                norm[b] = std::sqrt(s2 + 1e-12);
                rms_sum[b] += std::sqrt(s2 / H + 1e-12);
            }
            for (int i = 0; i < 9; ++i) {
                for (int j = 0; j < 9; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < H; ++d) dot += vec[i][d] * vec[j][d];
                    cos_mat[i][j] += dot / (norm[i] * norm[j]);
                }
            }
            for (int i = 0; i < 8; ++i) {
                double d2 = 0.0;
                for (int d = 0; d < H; ++d) {
                    double diff = vec[i + 1][d] - vec[i][d];
                    d2 += diff * diff;
                }
                rel_step[i] += std::sqrt(d2) / norm[i];
            }
            // Output query AttnRes weights over 0..8 (matches Inkling RMSNorm(b_i) dot q!)
            double sc[9], mx = -1e30;
            for (int b = 0; b < 9; ++b) {
                double inv_rms = 1.0 / std::sqrt((norm[b] * norm[b]) / H + 1e-6);
                double dot = 0.0;
                for (int d = 0; d < H; ++d) dot += (vec[b][d] * inv_rms) * h_out_q[d];
                sc[b] = dot;
                if (dot > mx) mx = dot;
            }
            double esum = 0.0;
            for (int b = 0; b < 9; ++b) esum += std::exp(sc[b] - mx);
            for (int b = 0; b < 9; ++b) out_w_sum[b] += std::exp(sc[b] - mx) / esum;

            // Global layers L5..L47 mlp_q weights over available blocks [0..b+1]
            for (int gb = 0; gb < 8; ++gb) {
                int nb = gb + 2; // blocks [0..gb] + partial (gb+1)
                double gsc[9], gmx = -1e30;
                for (int j = 0; j < nb; ++j) {
                    double inv_rms = 1.0 / std::sqrt((norm[j] * norm[j]) / H + 1e-6);
                    double dot = 0.0;
                    for (int d = 0; d < H; ++d) dot += (vec[j][d] * inv_rms) * blk_mlpq[gb][d];
                    gsc[j] = dot;
                    if (dot > gmx) gmx = dot;
                }
                double ges = 0.0;
                for (int j = 0; j < nb; ++j) ges += std::exp(gsc[j] - gmx);
                for (int j = 0; j < nb; ++j) blk_w_sum[gb][j] += std::exp(gsc[j] - gmx) / ges;
            }
            total_toks++;
        }
    }

    printf("\n========================================================================================================\n");
    printf("PART 1: INKLING-2-SMALL 9-BLOCK AttnRes MANIFOLD GEOMETRY (%d tokens across %zu prompts)\n", total_toks, prompts.size());
    printf("========================================================================================================\n");
    printf("%-10s | %8s | %8s | %8s | %8s | %10s\n", "Block", "RMS_Norm", "cos(prev)", "cos(-2)", "relStep", "OutQuery_W");
    printf("--------------------------------------------------------------------------------------------------------\n");
    for (int b = 0; b < 9; ++b) {
        double c1 = (b >= 1) ? (cos_mat[b][b - 1] / total_toks) : 1.0;
        double c2 = (b >= 2) ? (cos_mat[b][b - 2] / total_toks) : 1.0;
        double rs = (b >= 1) ? (rel_step[b - 1] / total_toks) : 0.0;
        printf("%-10s | %8.3f | %8.4f | %8.4f | %8.4f | %9.2f%%\n",
               bnames[b], rms_sum[b] / total_toks, c1, c2, rs, 100.0 * out_w_sum[b] / total_toks);
    }

    printf("\nLearned AttnRes Attention Weights of Global Layers L5..L47 (rows) over Blocks Emb..B7 (cols):\n");
    printf("%-10s |", "Layer");
    for (int j = 0; j < 9; ++j) printf(" %8s", bnames[j]);
    printf("\n--------------------------------------------------------------------------------------------------------\n");
    for (int gb = 0; gb < 8; ++gb) {
        printf("L%02d(B%d)   |", gb * 6 + 5, gb);
        for (int j = 0; j < 9; ++j) {
            if (j <= gb + 1) printf(" %7.1f%%", 100.0 * blk_w_sum[gb][j] / total_toks);
            else printf("        -");
        }
        printf("\n");
    }

    // 2. Zero-Shot T=2 Loop Perturbation Probe across ALL AttnRes-aligned candidate windows!
    struct Cand { const char* name; int l0; int l1; };
    std::vector<Cand> cands = {
        {"B2 (L12..17,  6L)", 12, 17},
        {"B3 (L18..23,  6L)", 18, 23},
        {"B4 (L24..29,  6L)", 24, 29},
        {"B5 (L30..35,  6L)", 30, 35},
        {"B6 (L36..41,  6L)", 36, 41},
        {"B7 (L42..47,  6L)", 42, 47},
        {"B3-4(L18..29,12L)", 18, 29},
        {"B4-5(L24..35,12L)", 24, 35},
        {"B5-6(L30..41,12L)", 30, 41},
    };

    printf("\n========================================================================================================\n");
    printf("PART 2: ZERO-SHOT T=2 LOOP PERTURBATION PROBE (%zu prompts x %d exact full-vocab positions = %zu pos)\n",
           prompts.size(), n_eval, prompts.size() * n_eval);
    printf("========================================================================================================\n");
    for (int mode : {1, 0}) {
        printf("\n--- Topology: %s ---\n",
               mode == 1 ? "Mode 1: Ouro Blend-Out (Pass2 runs from Pass1 out; out=(1-g)*p1 + g*p2; prelude intact)"
                         : "Mode 0: Carry-In (Pass2 entry=(1-g)*b_prev + g*p1; takes Pass2 out; prelude intact)");
        printf("%-18s | %-5s | %8s | %8s | %9s | %9s | %9s\n",
               "Window", "gamma", "Mean_KL", "Top1_Acc", "Delta_CE", "cos(p2,p1)", "relDelta");
        printf("--------------------------------------------------------------------------------------------------------\n");
        for (const auto& c : cands) {
            for (float gamma : {0.25f, 1.0f}) {
                eng.loop_probe.active = true;
                eng.loop_probe.l_start = c.l0;
                eng.loop_probe.l_end = c.l1;
                eng.loop_probe.mode = mode;
                eng.loop_probe.gamma = gamma;
                double kl = 0.0, t1 = 0.0, dce = 0.0, pcos = 0.0, prel = 0.0;
                for (size_t pi = 0; pi < prompts.size(); ++pi) {
                    std::vector<float> tst_logits;
                    eng.probe_forward_logits(prompts[pi], n_eval, tst_logits, nullptr);
                    auto st = compare_seq_logits(ref_logits[pi], tst_logits, prompts[pi], n_eval, V);
                    kl += st.mean_kl;
                    t1 += st.top1_acc;
                    dce += st.delta_ce;
                    pcos += eng.loop_probe.last_p1_p2_cos;
                    prel += eng.loop_probe.last_p1_p2_rel_delta;
                }
                double inv = 1.0 / prompts.size();
                printf("%-18s | %5.2f | %8.4f | %7.2f%% | %+9.4f | %9.4f | %9.4f\n",
                       c.name, gamma, kl * inv, t1 * inv, dce * inv, pcos * inv, prel * inv);
                fflush(stdout);
            }
        }
    }
    return 0;
}
