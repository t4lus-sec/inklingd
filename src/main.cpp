// inkd_bench: Native Inkling-2-Small Blackwell sm_120a Parity + Prefill/Decode Hillclimbing Benchmark!
#include "inkling_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace inkd;

static DenseFormat parse_fmt(const std::string& s) {
    if (s == "nf12") return DenseFormat::NF12;
    if (s == "fp8") return DenseFormat::FP8;
    if (s == "mxfp8") return DenseFormat::MXFP8;
    if (s == "nvfp4") return DenseFormat::NVFP4;
    return DenseFormat::BF16;
}

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static void print_usage(const char* prog) {
    fprintf(stderr,
        "inkd_bench — Native Blackwell (sm_120a) inference & benchmark CLI for Inkling-2-Small EXL3\n\n"
        "Usage:\n"
        "  %s --model /path/to/Inkling-2-Small-EXL3-2.55bpw [options]\n\n"
        "Model & Memory Options:\n"
        "  --model <PATH>            Path to Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw checkpoint\n"
        "                            (default: $INKD_MODEL_DIR or ./models/Inkling-2-Small-EXL3-2.55bpw)\n"
        "  --max-context <N>         Maximum KV context length (default: 16384)\n"
        "  --chunk <N>               Prefill chunk size / max batch rows (default: 128; e.g. 8192 for 16K prefill)\n"
        "  --vram-expert-gib <G>     VRAM budget for cached EXL3 experts in GiB (default: 82.0)\n"
        "  --pinned-ram-gib <G>      Pinned host RAM budget for cold EXL3 experts in GiB (default: 140.0)\n"
        "  --hot-map <FILE>          Expert hot-map file to prioritize hottest experts in VRAM\n"
        "  --dump-hot-map <FILE>     Write observed expert frequencies to a hot-map file\n"
        "  --threads <N>             Host loader threads (default: 10)\n\n"
        "Precision & Speculative Decoding (MTP) Options:\n"
        "  --dense-fmt <FMT>         Dense linear format: bf16 | mxfp8 | fp8 | nvfp4 | nf12 (default: bf16)\n"
        "  --mtp <0|1>               Enable lossless Block-(depth+1) MTP speculative decoding (default: 0)\n"
        "  --mtp-fmt <FMT>           MTP head linear format: bf16 | mxfp8 | fp8 | nvfp4 | nf12 (default: bf16)\n"
        "  --mtp-depth <D>           MTP draft depth (default: 7 -> Block-8 verification)\n"
        "  --mtp-stop-conf <F>       Optional lossless confidence cutoff (default: 0.0)\n"
        "  --mtp-min-depth <D>       Minimum verified drafts when --mtp-stop-conf > 0 (default: 2)\n"
        "  --graphs <0|1>            Enable CUDA Graph capture for 48-layer decode (default: 1)\n"
        "  --overlap <0|1>           Enable Dual-DMA expert overlap streaming (default: 1)\n"
        "  --dyn-cache <0|1>         Enable dynamic VRAM/RAM expert cache swaps (default: 1)\n\n"
        "Prompt, Generation & Benchmark Options:\n"
        "  --prompt-ids <CSV>        Comma-separated input token IDs (default: 1,2,3)\n"
        "  --prompt-file <FILE>      Read comma-separated input token IDs from a file\n"
        "  --gen-tokens <N>          Number of tokens to generate (default: 64)\n"
        "  --parity-check            Compare RAW vs MTP greedy tokens for bit-exactness\n"
        "  --bench-prefill <N>       Repeat prompt to N tokens for prefill benchmarking\n"
        "  --bench-prefill-suite     Run 1K / 4K / 16K prefill benchmark suite\n"
        "  --real-prefill-file <F>   Run 4K / 16K prefill benchmark on real token CSV\n"
        "  --dump-logits <FILE>      Dump last-prompt float32 logits binary for KL verification\n"
        "  --profile                 Print per-component timing breakdown\n\n"
        "Long-Context Gate-2 DSA & FP8 KV Options:\n"
        "  --dsa-weights <FILE>      8-layer GQA-8 r=32 Lightning Indexer binary weights\n"
        "  --dsa-topk <K>            Far keys retained per KV head (default: 2048)\n"
        "  --dsa-virt-c <F>          Causal virtual summary-token logit offset (default: 0.25; <-100 disables)\n"
        "  --kv-fp8 <0|1>            Enable FP8 E4M3 global KV cache (default: 0)\n\n"
        "  -h, --help                Show this help message and exit\n",
        prog);
}

static bool path_exists(const std::string& p) {
    struct stat st {};
    return stat(p.c_str(), &st) == 0;
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    const char* env_model = std::getenv("INKD_MODEL_DIR");
    cfg.model_dir = (env_model && env_model[0] != '\0')
        ? std::string(env_model)
        : std::string("./models/Inkling-2-Small-EXL3-2.55bpw");
    int gen_tokens = 64;
    int bench_prefill_len = 0;
    int mtp_depth = 7;
    bool parity_check = false;
    bool bench_prefill_suite = false;
    bool mtp_sweep = false;
    bool conf_sweep = false;
    bool lookahead_sweep = false;
    bool profile_tail = false;
    std::string prompt_csv = "1,2,3";
    std::string dump_hot_map;
    std::string dump_logits;
    std::string real_prefill_file;
    std::string prompt_file;
    std::string dsa_manifest;
    std::string dsa_out_dir;
    int dsa_q_min = 1088;
    int dsa_q_stride = 8;
    int dsa_q_tail = 128;
    bool dsa_dump_qin = true;
    bool dsa_dump_v = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        else if (a == "--model") cfg.model_dir = next();
        else if (a == "--max-context") cfg.max_context = std::stoi(next());
        else if (a == "--chunk") cfg.max_batch_rows = std::stoi(next());
        else if (a == "--vram-expert-gib") cfg.vram_expert_gib = std::stod(next());
        else if (a == "--pinned-ram-gib") cfg.pinned_ram_gib = std::stod(next());
        else if (a == "--dense-fmt") cfg.dense_fmt = parse_fmt(next());
        else if (a == "--mtp-fmt") cfg.mtp_fmt = parse_fmt(next());
        else if (a == "--mtp") cfg.enable_mtp = (std::stoi(next()) != 0);
        else if (a == "--mtp-depth") mtp_depth = std::stoi(next());
        else if (a == "--hot-map") cfg.hot_map_path = next();
        else if (a == "--dump-hot-map") dump_hot_map = next();
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--real-prefill-file") real_prefill_file = next();
        else if (a == "--prompt-file") prompt_file = next();
        else if (a == "--prompt-ids") prompt_csv = next();
        else if (a == "--dsa-weights") cfg.dsa_weights_path = next();
        else if (a == "--dsa-topk") cfg.dsa_topk = std::stoi(next());
        else if (a == "--dsa-virt-c") cfg.dsa_virt_c = std::stof(next());
        else if (a == "--kv-fp8") cfg.kv_fp8 = (std::stoi(next()) != 0);
        else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
        else if (a == "--bench-prefill") bench_prefill_len = std::stoi(next());
        else if (a == "--bench-prefill-suite") bench_prefill_suite = true;
        else if (a == "--mtp-sweep") mtp_sweep = true;
        else if (a == "--conf-sweep") conf_sweep = true;
        else if (a == "--mtp-stop-conf") cfg.mtp_stop_conf = std::stof(next());
        else if (a == "--mtp-min-depth") cfg.mtp_min_depth = std::stoi(next());
        else if (a == "--lookahead-sweep") lookahead_sweep = true;
        else if (a == "--lookahead") cfg.lookahead_max = std::stoi(next());
        else if (a == "--lookahead-min-layer") cfg.lookahead_min_layer = std::stoi(next());
        else if (a == "--parity-check") parity_check = true;
        else if (a == "--profile") cfg.profile = true;
        else if (a == "--profile-tail") profile_tail = true;
        else if (a == "--overlap") cfg.overlap_experts = (std::stoi(next()) != 0);
        else if (a == "--dyn-cache") cfg.enable_dyn_cache = (std::stoi(next()) != 0);
        else if (a == "--graphs") cfg.enable_graphs = (std::stoi(next()) != 0);
        else if (a == "--fold-fp8") cfg.fold_fp8 = (std::stoi(next()) != 0);
        else if (a == "--threads") cfg.load_threads = std::stoi(next());
        else if (a == "--dsa-extract-manifest") dsa_manifest = next();
        else if (a == "--dsa-out-dir") dsa_out_dir = next();
        else if (a == "--dsa-q-min") dsa_q_min = std::stoi(next());
        else if (a == "--dsa-q-stride") dsa_q_stride = std::stoi(next());
        else if (a == "--dsa-q-tail") dsa_q_tail = std::stoi(next());
        else if (a == "--dsa-dump-qin") dsa_dump_qin = (std::stoi(next()) != 0);
        else if (a == "--dsa-dump-v") dsa_dump_v = (std::stoi(next()) != 0);
        else {
            fprintf(stderr, "Error: unknown argument '%s'\nRun '%s --help' for usage.\n", a.c_str(), argv[0]);
            return 1;
        }
    }

    if (!path_exists(cfg.model_dir) ||
        !path_exists(cfg.model_dir + "/model-dense-00001-of-00024.safetensors") ||
        !path_exists(cfg.model_dir + "/model-experts-00.safetensors")) {
        fprintf(stderr,
            "Error: Inkling-2-Small EXL3 checkpoint not found or incomplete at:\n"
            "  %s\n\n"
            "Point inkd at an existing Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw directory via:\n"
            "  --model /path/to/Inkling-2-Small-EXL3-2.55bpw\n"
            "or set the environment variable:\n"
            "  export INKD_MODEL_DIR=/path/to/Inkling-2-Small-EXL3-2.55bpw\n"
            "or run:\n"
            "  ./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw\n",
            cfg.model_dir.c_str());
        return 1;
    }

    InklingEngine eng;
    eng.init(cfg);

    if (!dsa_manifest.empty()) {
        if (dsa_out_dir.empty()) throw std::runtime_error("--dsa-out-dir required with --dsa-extract-manifest");
        mkdir(dsa_out_dir.c_str(), 0755);
        std::ifstream mf(dsa_manifest);
        if (!mf) throw std::runtime_error("Cannot open DSA manifest: " + dsa_manifest);
        std::string line;
        int n_docs = 0;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string doc_id, csv_path;
            iss >> doc_id >> csv_path;
            if (doc_id.empty() || csv_path.empty()) continue;
            std::ifstream tf(csv_path);
            if (!tf) throw std::runtime_error("Cannot open token csv: " + csv_path);
            std::string csv;
            std::getline(tf, csv);
            std::vector<int> ids = parse_ids(csv);
            if (static_cast<int>(ids.size()) > cfg.max_context) ids.resize(cfg.max_context);
            std::string ddir = dsa_out_dir + "/" + doc_id;
            eng.prefill_and_dump_dsa(ids, ddir, dsa_q_min, dsa_q_stride, dsa_q_tail, dsa_dump_qin, dsa_dump_v);
            n_docs++;
        }
        fprintf(stderr, "[dsa-extract] Completed %d documents -> %s\n", n_docs, dsa_out_dir.c_str());
        if (!dump_hot_map.empty()) eng.expert_store.dump_hot_map(dump_hot_map);
        return 0;
    }

    std::vector<int> prompt;
    if (!prompt_file.empty()) {
        std::ifstream pfs(prompt_file);
        if (!pfs) throw std::runtime_error("Cannot open --prompt-file: " + prompt_file);
        std::string csv;
        std::getline(pfs, csv);
        prompt = parse_ids(csv);
    } else {
        prompt = parse_ids(prompt_csv);
    }
    if (bench_prefill_len > 0) {
        // Repeat prompt pattern up to bench_prefill_len tokens
        std::vector<int> big;
        big.reserve(bench_prefill_len);
        while (static_cast<int>(big.size()) < bench_prefill_len) {
            for (int x : prompt) {
                big.push_back(x);
                if (static_cast<int>(big.size()) >= bench_prefill_len) break;
            }
        }
        prompt = std::move(big);
    }

    auto run_once = [&](bool use_mtp, const std::string& tag, const std::string& logit_out, std::vector<int>& out_gen) {
        eng.cfg.enable_mtp = use_mtp;
        std::vector<float> logits(logit_out.empty() ? 0 : InklingEngine::UNPADDED_VOCAB);
        eng.prof.reset();
        eng.expert_store.stat_vram_hits = 0;
        eng.expert_store.stat_ram_misses = 0;
        eng.expert_store.stat_h2d_bytes = 0;
        eng.expert_store.stat_swaps = 0;
        eng.expert_store.stat_la_prefetched = 0;
        eng.expert_store.stat_la_hits = 0;

        auto t_pf0 = std::chrono::steady_clock::now();
        int cur = eng.prefill(prompt, logit_out.empty() ? nullptr : logits.data());
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        fprintf(stderr, "[bench:%s] PREFILL %zu tokens in %.3fs -> %.1f tok/s | first_pred=%d\n",
                tag.c_str(), prompt.size(), pf_s, prompt.size() / std::max(pf_s, 1e-6), cur);
        if (!logit_out.empty()) {
            std::ofstream ofs(logit_out, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
            fprintf(stderr, "[bench:%s] Saved %zu float32 logits -> %s\n", tag.c_str(), logits.size(), logit_out.c_str());
        }

        eng.prof.reset();
        eng.expert_store.stat_vram_hits = 0;
        eng.expert_store.stat_ram_misses = 0;
        eng.expert_store.stat_h2d_bytes = 0;
        eng.expert_store.stat_swaps = 0;
        eng.expert_store.stat_la_prefetched = 0;
        eng.expert_store.stat_la_hits = 0;

        out_gen.clear();
        out_gen.push_back(cur);
        int mtp_steps = 0;
        auto t_dec0 = std::chrono::steady_clock::now();
        if (!use_mtp) {
            for (int i = 1; i < gen_tokens; ++i) {
                cur = eng.decode_step(cur);
                out_gen.push_back(cur);
            }
        } else {
            while (static_cast<int>(out_gen.size()) < gen_tokens) {
                auto acc = eng.decode_step_mtp(cur, mtp_depth);
                mtp_steps++;
                for (int t : acc) {
                    out_gen.push_back(t);
                    cur = t;
                    if (static_cast<int>(out_gen.size()) >= gen_tokens) break;
                }
            }
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        int n_gen = static_cast<int>(out_gen.size()) - 1;
        uint64_t hits = eng.expert_store.stat_vram_hits;
        uint64_t misses = eng.expert_store.stat_ram_misses;
        double hit_pct = (hits + misses) > 0 ? 100.0 * hits / (hits + misses) : 0.0;
        double h2d_gb = eng.expert_store.stat_h2d_bytes / 1e9;

        fprintf(stderr,
                "[bench:%s] DECODE %d tokens in %.3fs -> %.2f tok/s | vram_hit=%.1f%% (%llu/%llu) | h2d=%.2f GB (%.1f GB/s) | swaps=%llu",
                tag.c_str(), n_gen, dec_s, n_gen / std::max(dec_s, 1e-6), hit_pct,
                (unsigned long long)hits, (unsigned long long)(hits + misses),
                h2d_gb, h2d_gb / std::max(dec_s, 1e-6),
                (unsigned long long)eng.expert_store.stat_swaps);
        if (eng.expert_store.stat_la_prefetched > 0) {
            double la_rec = misses > 0 ? 100.0 * eng.expert_store.stat_la_hits / misses : 0.0;
            double la_prec = 100.0 * eng.expert_store.stat_la_hits / eng.expert_store.stat_la_prefetched;
            fprintf(stderr, " | la_rec=%.1f%% la_prec=%.1f%% (%llu/%llu)",
                    la_rec, la_prec, (unsigned long long)eng.expert_store.stat_la_hits,
                    (unsigned long long)eng.expert_store.stat_la_prefetched);
        }
        fprintf(stderr, "\n");
        if (use_mtp && mtp_steps > 0) {
            fprintf(stderr, "[bench:%s] MTP Block-%d: %d steps -> %.2f avg accepted tok/step\n",
                    tag.c_str(), mtp_depth + 1, mtp_steps, static_cast<double>(n_gen) / mtp_steps);
        }
        if (eng.cfg.profile && eng.prof.calls > 0) {
            double c = static_cast<double>(eng.prof.calls);
            fprintf(stderr,
                    "[profile:%s (%d calls)] total=%.2fms | dense=%.2fms attn=%.2fms sconv_ar=%.2fms "
                    "router=%.2fms ex_stage=%.2fms ex_compute=%.2fms unembed=%.2fms mtp_abs=%.2fms mtp_draft=%.2fms\n",
                    tag.c_str(), eng.prof.calls, eng.prof.total_ms / c, eng.prof.dense_ms / c, eng.prof.attn_ms / c,
                    eng.prof.sconv_ar_ms / c, eng.prof.router_ms / c, eng.prof.expert_stage_ms / c,
                    eng.prof.expert_compute_ms / c, eng.prof.unembed_ms / c,
                    eng.prof.mtp_absorb_ms / c, eng.prof.mtp_draft_ms / c);
        }
    };

    std::vector<int> generated;
    if (parity_check && cfg.enable_mtp) {
        std::vector<int> raw_gen, mtp_gen;
        run_once(false, "RAW", dump_logits, raw_gen);
        run_once(true, "MTP", "", mtp_gen);
        bool exact = (raw_gen == mtp_gen);
        fprintf(stderr, "[PARITY] RAW vs MTP (%zu tokens): %s\n", raw_gen.size(), exact ? "100% BIT-EXACT MATCH!" : "MISMATCH!");
        if (!exact) {
            for (size_t i = 0; i < std::min(raw_gen.size(), mtp_gen.size()); ++i) {
                if (raw_gen[i] != mtp_gen[i]) {
                    fprintf(stderr, "[PARITY] First diff at idx %zu: raw=%d vs mtp=%d\n", i, raw_gen[i], mtp_gen[i]);
                    break;
                }
            }
        }
        generated = raw_gen;
        if (mtp_sweep) {
            for (int d : {2, 3, 4, 5, 6, 7}) {
                mtp_depth = d;
                std::vector<int> sw_gen;
                run_once(true, "MTP-d" + std::to_string(d), "", sw_gen);
                fprintf(stderr, "[PARITY-d%d] %s\n", d, (sw_gen == raw_gen) ? "EXACT" : "MISMATCH");
            }
        }
        if (conf_sweep) {
            float saved_c = eng.cfg.mtp_stop_conf;
            mtp_depth = 7;
            for (float c : {0.0f, 0.15f, 0.25f, 0.35f, 0.45f}) {
                eng.cfg.mtp_stop_conf = c;
                std::vector<int> cg_gen;
                char lbl[32];
                snprintf(lbl, sizeof(lbl), "CONF-%.2f-d7", c);
                run_once(true, lbl, "", cg_gen);
                fprintf(stderr, "[PARITY-%s] %s\n", lbl, (cg_gen == raw_gen) ? "EXACT" : "MISMATCH");
            }
            eng.cfg.mtp_stop_conf = saved_c;
        }
        if (lookahead_sweep) {
            int saved_la = eng.cfg.lookahead_max;
            mtp_depth = 6;
            for (int la : {0, 1, 2, 3, 4}) {
                eng.cfg.lookahead_max = la;
                std::vector<int> la_gen;
                run_once(true, "LA-" + std::to_string(la) + "-d6", "", la_gen);
                fprintf(stderr, "[PARITY-LA%d] %s\n", la, (la_gen == raw_gen) ? "EXACT" : "MISMATCH");
            }
            eng.cfg.lookahead_max = saved_la;
        }
    } else {
        run_once(cfg.enable_mtp, cfg.enable_mtp ? "MTP" : "RAW", dump_logits, generated);
    }

    if (bench_prefill_suite) {
        eng.cfg.enable_mtp = false;
        for (int plen : {1024, 4096, 16384}) {
            if (plen > cfg.max_context - 8) continue;
            std::vector<int> big;
            big.reserve(plen);
            while (static_cast<int>(big.size()) < plen) {
                for (int x : prompt) {
                    big.push_back(x);
                    if (static_cast<int>(big.size()) >= plen) break;
                }
            }
            eng.prof.reset();
            eng.expert_store.stat_vram_hits = 0;
            eng.expert_store.stat_ram_misses = 0;
            eng.expert_store.stat_h2d_bytes = 0;
            auto t0 = std::chrono::steady_clock::now();
            int pred = eng.prefill(big, nullptr);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            uint64_t h = eng.expert_store.stat_vram_hits, m = eng.expert_store.stat_ram_misses;
            double hp = (h + m) > 0 ? 100.0 * h / (h + m) : 0.0;
            fprintf(stderr, "[prefill-suite] len=%d in %.3fs -> %.1f tok/s | hit=%.1f%% | h2d=%.2fGB | pred=%d\n",
                    plen, dt, plen / std::max(dt, 1e-6), hp, eng.expert_store.stat_h2d_bytes / 1e9, pred);
            if (cfg.profile && eng.prof.calls > 0) {
                double c = static_cast<double>(eng.prof.calls);
                fprintf(stderr,
                        "  [pf-prof %d chunks] chunk=%.1fms | dense=%.1f attn=%.1f sconv=%.1f rtr=%.1f stage=%.1f ex=%.1f unemb=%.1f\n",
                        eng.prof.calls, eng.prof.total_ms / c, eng.prof.dense_ms / c, eng.prof.attn_ms / c,
                        eng.prof.sconv_ar_ms / c, eng.prof.router_ms / c, eng.prof.expert_stage_ms / c,
                        eng.prof.expert_compute_ms / c, eng.prof.unembed_ms / c);
            }
        }
    }

    if (!real_prefill_file.empty()) {
        std::ifstream ifs(real_prefill_file);
        std::string csv;
        std::getline(ifs, csv);
        std::vector<int> real_ids = parse_ids(csv);
        eng.cfg.enable_mtp = false;
        for (int plen : {4096, 16384}) {
            if (plen > static_cast<int>(real_ids.size()) || plen > cfg.max_context - 8) continue;
            std::vector<int> sub(real_ids.begin(), real_ids.begin() + plen);
            eng.prof.reset();
            eng.expert_store.stat_vram_hits = 0;
            eng.expert_store.stat_ram_misses = 0;
            eng.expert_store.stat_h2d_bytes = 0;
            auto t0 = std::chrono::steady_clock::now();
            int pred = eng.prefill(sub, nullptr);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            uint64_t h = eng.expert_store.stat_vram_hits, m = eng.expert_store.stat_ram_misses;
            double hp = (h + m) > 0 ? 100.0 * h / (h + m) : 0.0;
            fprintf(stderr, "[real-prefill] len=%d in %.3fs -> %.1f tok/s | hit=%.1f%% | h2d=%.2fGB | pred=%d\n",
                    plen, dt, plen / std::max(dt, 1e-6), hp, eng.expert_store.stat_h2d_bytes / 1e9, pred);
        }
    }

    if (profile_tail) {
        // Short profiled pass on warm cache to pinpoint exact ms/component without affecting main benchmarks!
        eng.cfg.profile = true;
        int saved_gen = gen_tokens;
        gen_tokens = 32;
        std::vector<int> ptmp;
        run_once(false, "PROF-RAW", "", ptmp);
        if (cfg.enable_mtp) {
            mtp_depth = 6;
            run_once(true, "PROF-MTP-d6", "", ptmp);
        }
        // Profile full chunk-sized prefill
        eng.cfg.enable_mtp = false;
        int pf_len = std::max(1024, cfg.max_batch_rows);
        std::vector<int> big1k;
        big1k.reserve(pf_len);
        while (static_cast<int>(big1k.size()) < pf_len) {
            for (int x : prompt) {
                big1k.push_back(x);
                if (static_cast<int>(big1k.size()) >= pf_len) break;
            }
        }
        eng.prof.reset();
        eng.prefill(big1k, nullptr);
        if (eng.prof.calls > 0) {
            double c = static_cast<double>(eng.prof.calls);
            fprintf(stderr,
                    "[profile:PREFILL-1K (%d chunks)] chunk=%.1fms | dense=%.1f attn=%.1f sconv=%.1f rtr=%.1f stage=%.1f ex=%.1f unemb=%.1f\n",
                    eng.prof.calls, eng.prof.total_ms / c, eng.prof.dense_ms / c, eng.prof.attn_ms / c,
                    eng.prof.sconv_ar_ms / c, eng.prof.router_ms / c, eng.prof.expert_stage_ms / c,
                    eng.prof.expert_compute_ms / c, eng.prof.unembed_ms / c);
        }
        gen_tokens = saved_gen;
        eng.cfg.profile = false;
    }

    printf("GENERATED_IDS:");
    for (size_t i = 0; i < generated.size(); ++i) {
        printf("%s%d", i == 0 ? "" : ",", generated[i]);
    }
    printf("\n");

    if (!dump_hot_map.empty()) eng.expert_store.dump_hot_map(dump_hot_map);
    return 0;
}
