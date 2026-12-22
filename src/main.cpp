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

static int parse_gpu_route(const std::string& s) {
    if (s == "0" || s == "off" || s == "false") return 0;
    if (s == "1" || s == "on" || s == "true") return 1;
    if (s == "2" || s == "check") return 2;
    throw std::runtime_error("Invalid --gpu-route value (expected 0|1|check): " + s);
}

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

int main(int argc, char** argv) {
    EngineConfig cfg;
    cfg.model_dir = "/mnt/nvme/models/Inkling-2-Small-EXL3-2.55bpw";
    int gen_tokens = 64;
    int bench_prefill_len = 0;
    int mtp_depth = 7;
    float bench_temp = 0.0f;
    float bench_top_p = 0.95f;
    bool parity_check = false;
    bool bench_prefill_suite = false;
    std::string bench_ctx_suite;
    bool mtp_sweep = false;
    bool conf_sweep = false;
    bool lookahead_sweep = false;
    bool decode_sweep = false;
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
    std::string shared_dump_manifest;
    std::string shared_out_dir;
    int shared_stride = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") cfg.model_dir = next();
        else if (a == "--max-context") cfg.max_context = std::stoi(next());
        else if (a == "--kv-init-context") cfg.kv_init_context = std::stoi(next());
        else if (a == "--chunk") cfg.max_batch_rows = std::stoi(next());
        else if (a == "--layer-major-rows") cfg.layer_major_rows = std::stoi(next());
        else if (a == "--vram-expert-gib") {
            std::string v = next();
            cfg.vram_expert_gib = (v == "auto" || v == "AUTO") ? 0.0 : std::stod(v);
        }
        else if (a == "--vram-headroom") cfg.vram_headroom_gib = std::stod(next());
        else if (a == "--pinned-ram-gib") cfg.pinned_ram_gib = std::stod(next());
        else if (a == "--ram-expert-gib") {
            std::string v = next();
            cfg.ram_expert_gib = (v == "all" || v == "ALL" || v == "unlimited") ? -1.0 : std::stod(v);
        }
        else if (a == "--dense-fmt") cfg.dense_fmt = parse_fmt(next());
        else if (a == "--mtp-fmt") cfg.mtp_fmt = parse_fmt(next());
        else if (a == "--mtp") cfg.enable_mtp = (std::stoi(next()) != 0);
        else if (a == "--mtp-depth") mtp_depth = std::stoi(next());
        else if (a == "--mtp-device-chain") cfg.mtp_device_chain = (std::stoi(next()) != 0);
        else if (a == "--mtp-vocab-cut") cfg.mtp_vocab_cut = std::stoi(next());
        else if (a == "--mtp-hot-vocab") cfg.mtp_hot_vocab = next();
        else if (a == "--mtp-weights") cfg.mtp_weights_path = next();
        else if (a == "--suffix-draft") cfg.suffix_draft = (std::stoi(next()) != 0);
        else if (a == "--h1") cfg.h1_enable = (std::stoi(next()) != 0);
        else if (a == "--h1-theta") cfg.h1_theta = std::stod(next());
        else if (a == "--h1-ram-ms") cfg.h1_ram_ms = std::stod(next());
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
        else if (a == "--shadow-kv") cfg.shadow_kv = (std::stoi(next()) != 0);
        else if (a == "--shadow-kv-cache-tokens") cfg.shadow_kv_cache_tokens = std::stoi(next());
        else if (a == "--shadow-kv-admit") cfg.shadow_kv_admit_mode = std::stoi(next());
        else if (a == "--shadow-kv-max-promote") cfg.shadow_kv_max_promote = std::stoi(next());
        else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
        else if (a == "--temp") bench_temp = std::stof(next());
        else if (a == "--top-p") bench_top_p = std::stof(next());
        else if (a == "--bench-prefill") bench_prefill_len = std::stoi(next());
        else if (a == "--bench-prefill-suite") bench_prefill_suite = true;
        else if (a == "--bench-ctx-suite") bench_ctx_suite = next();
        else if (a == "--mtp-sweep") mtp_sweep = true;
        else if (a == "--conf-sweep") conf_sweep = true;
        else if (a == "--mtp-stop-conf") cfg.mtp_stop_conf = std::stof(next());
        else if (a == "--mtp-ze-tau") cfg.mtp_ze_tau = std::stof(next());
        else if (a == "--mtp-ze-cum") cfg.mtp_ze_cum_min = std::stof(next());
        else if (a == "--mtp-min-depth") cfg.mtp_min_depth = std::stoi(next());
        else if (a == "--mtp-draft-temp-scale") cfg.mtp_draft_temp_scale = std::stof(next());
        else if (a == "--lookahead-sweep") lookahead_sweep = true;
        else if (a == "--decode-sweep") decode_sweep = true;
        else if (a == "--lookahead-max" || a == "--lookahead") cfg.lookahead_max = std::stoi(next());
        else if (a == "--lookahead-min-layer") cfg.lookahead_min_layer = std::stoi(next());
        else if (a == "--parity-check") parity_check = true;
        else if (a == "--profile") cfg.profile = true;
        else if (a == "--event-profile") cfg.event_profile = true;
        else if (a == "--profile-tail") profile_tail = true;
        else if (a == "--overlap") cfg.overlap_experts = (std::stoi(next()) != 0);
        else if (a == "--dyn-cache") cfg.enable_dyn_cache = (std::stoi(next()) != 0);
        else if (a == "--graphs") cfg.enable_graphs = (std::stoi(next()) != 0);
        else if (a == "--l2-prefetch") cfg.l2_prefetch = std::stoi(next());
        else if (a == "--l2-prefetch-mib") cfg.l2_prefetch_mib = std::stoi(next());
        else if (a == "--moe-spin-us") cfg.moe_spin_us = std::stoi(next());
        else if (a == "--gpu-route") cfg.gpu_route = parse_gpu_route(next());
        else if (a == "--fold-fp8") cfg.fold_fp8 = (std::stoi(next()) != 0);
        else if (a == "--threads") cfg.load_threads = std::stoi(next());
        else if (a == "--dsa-extract-manifest") dsa_manifest = next();
        else if (a == "--dsa-out-dir") dsa_out_dir = next();
        else if (a == "--dsa-q-min") dsa_q_min = std::stoi(next());
        else if (a == "--dsa-q-stride") dsa_q_stride = std::stoi(next());
        else if (a == "--dsa-q-tail") dsa_q_tail = std::stoi(next());
        else if (a == "--dsa-dump-qin") dsa_dump_qin = (std::stoi(next()) != 0);
        else if (a == "--dsa-dump-v") dsa_dump_v = (std::stoi(next()) != 0);
        else if (a == "--shared-experts") cfg.shared_experts_path = next();
        else if (a == "--shared-fmt") cfg.shared_fmt = parse_fmt(next());
        else if (a == "--shared-dump-manifest") { shared_dump_manifest = next(); cfg.keep_mlp_normed_separate = true; }
        else if (a == "--shared-out-dir") shared_out_dir = next();
        else if (a == "--shared-stride") shared_stride = std::stoi(next());
        else if (a == "--adapter") cfg.adapter_path = next();
        else if (a == "--loop-b5") {
            const bool en = (std::stoi(next()) != 0);
            cfg.loop_b5 = en;
            cfg.loop_b5_disabled = !en;
        }
        else if (a == "--loop-b5-tau-halt") cfg.loop_b5_tau_halt = std::stof(next());
        else if (a == "--loop-b5-prefill-t2") cfg.loop_b5_prefill_t2 = (std::stoi(next()) != 0);
        else if (a == "--loop-b5-stochastic") cfg.loop_b5_stochastic = (std::stoi(next()) != 0);
        else if (a == "--loop-b5-sparse-p2") cfg.loop_b5_sparse_p2 = (std::stoi(next()) != 0);
        else if (a == "--loop-b5-pin-mode") {
            std::string v = next();
            if (v == "full" || v == "1") cfg.loop_b5_pin_mode = 1;
            else if (v == "knapsack" || v == "2") cfg.loop_b5_pin_mode = 2;
            else cfg.loop_b5_pin_mode = 0;
        }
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

    if (!shared_dump_manifest.empty()) {
        if (shared_out_dir.empty()) throw std::runtime_error("--shared-out-dir required with --shared-dump-manifest");
        mkdir(shared_out_dir.c_str(), 0755);
        std::ifstream mf(shared_dump_manifest);
        if (!mf) throw std::runtime_error("Cannot open shared-dump manifest: " + shared_dump_manifest);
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
            eng.prefill_and_dump_shared(ids, shared_out_dir, shared_stride, /*clear_files=*/(n_docs == 0));
            n_docs++;
        }
        fprintf(stderr, "[shared-extract] Completed %d documents -> %s (L0 rows=%llu, L30 rows=%llu)\n",
                n_docs, shared_out_dir.c_str(),
                static_cast<unsigned long long>(eng.shared_dump.dumped_rows[0]),
                static_cast<unsigned long long>(eng.shared_dump.dumped_rows[30]));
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

    int last_first_pred = -1;
    auto run_decode_only = [&](bool use_mtp, const std::string& tag, int first_tok, std::vector<int>& out_gen) {
        eng.cfg.enable_mtp = use_mtp;
        uint64_t skv_h0 = 0, skv_m0 = 0, skv_ov0 = 0, skv_b0 = 0;
        if (eng.shadow_kv_active) {
            eng.shadow_kv.sync_stats(eng.compute_stream);
            skv_h0 = eng.shadow_kv.stat_hits; skv_m0 = eng.shadow_kv.stat_misses;
            skv_ov0 = eng.shadow_kv.stat_overflow_pages; skv_b0 = eng.shadow_kv.stat_h2d_bytes;
        }
        eng.prof.reset();
        eng.ev_prof.reset();
        eng.loop_b5_stat_t1 = 0;
        eng.loop_b5_stat_t2 = 0;
        eng.loop_b5_stat_p2_rows_saved = 0;
        eng.spec_stats.reset();
        eng.suffix_policy.reset();
        eng.expert_store.stat_vram_hits = 0;
        eng.expert_store.stat_ram_misses = 0;
        eng.expert_store.stat_h2d_bytes = 0;
        eng.expert_store.stat_swaps = 0;
        eng.expert_store.stat_la_prefetched = 0;
        eng.expert_store.stat_la_hits = 0;
        eng.expert_store.stat_gpu_route_layers = 0;
        eng.expert_store.stat_gpu_route_mismatches = 0;
        eng.expert_store.stat_nvme_reads = 0;
        eng.expert_store.stat_nvme_bytes = 0;

        int cur = first_tok;
        out_gen.clear();
        out_gen.push_back(cur);
        int mtp_steps = 0;
        auto t_dec0 = std::chrono::steady_clock::now();
        if (!use_mtp) {
            for (int i = 1; i < gen_tokens; ++i) {
                cur = eng.decode_step(cur);
                out_gen.push_back(cur);
            }
        } else if (bench_temp > 1e-5f) {
            std::mt19937_64 rng(42);
            while (static_cast<int>(out_gen.size()) < gen_tokens) {
                int rem = gen_tokens - static_cast<int>(out_gen.size());
                auto acc = eng.decode_step_mtp_sampled(cur, mtp_depth, bench_temp, bench_top_p, rng, -1, rem);
                mtp_steps++;
                for (int t : acc) {
                    out_gen.push_back(t);
                    cur = t;
                    if (static_cast<int>(out_gen.size()) >= gen_tokens) break;
                }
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
        if (eng.cfg.lookahead_max > 0 || eng.expert_store.stat_la_prefetched > 0) {
            double la_rec = misses > 0 ? 100.0 * eng.expert_store.stat_la_hits / misses : 0.0;
            double la_hit = eng.expert_store.stat_la_prefetched > 0
                ? 100.0 * eng.expert_store.stat_la_hits / eng.expert_store.stat_la_prefetched : 0.0;
            fprintf(stderr, " | la_hit=%.1f%% (%llu/%llu) la_rec=%.1f%%",
                    la_hit, (unsigned long long)eng.expert_store.stat_la_hits,
                    (unsigned long long)eng.expert_store.stat_la_prefetched, la_rec);
        }
        if (eng.expert_store.stat_gpu_route_layers > 0 || eng.cfg.gpu_route == 2) {
            fprintf(stderr, " | gpu_route=%llu (mismatch=%llu)",
                    (unsigned long long)eng.expert_store.stat_gpu_route_layers,
                    (unsigned long long)eng.expert_store.stat_gpu_route_mismatches);
        }
        if (eng.expert_store.stat_nvme_reads > 0) {
            fprintf(stderr, " | nvme=%llu (%.2fGB)",
                    (unsigned long long)eng.expert_store.stat_nvme_reads,
                    eng.expert_store.stat_nvme_bytes / 1e9);
        }
        if (eng.shadow_kv_active) {
            eng.shadow_kv.sync_stats(eng.compute_stream);
            const uint64_t dh = eng.shadow_kv.stat_hits - skv_h0;
            const uint64_t dm = eng.shadow_kv.stat_misses - skv_m0;
            const uint64_t dov = eng.shadow_kv.stat_overflow_pages - skv_ov0;
            const uint64_t db = eng.shadow_kv.stat_h2d_bytes - skv_b0;
            const double hp = (dh + dm > 0) ? (100.0 * dh / (dh + dm)) : 100.0;
            fprintf(stderr, " | skv_dec: hit=%.1f%% miss=%llu ovf=%llu h2d=%.1fMB all_res=%d",
                    hp, (unsigned long long)dm, (unsigned long long)dov, db / double(1 << 20),
                    eng.shadow_kv.is_all_resident(0) ? 1 : 0);
        }
        fprintf(stderr, "\n");
        if (use_mtp && mtp_steps > 0) {
            fprintf(stderr,
                    "[bench:%s] MTP Block-%d: %d steps -> %.2f avg accepted tok/step | chain=%d vcut=%d | "
                    "copy_steps=%llu copy_acc=%llu/%llu | h1_cuts=%llu h1_rows_saved=%llu\n",
                    tag.c_str(), mtp_depth + 1, mtp_steps, static_cast<double>(n_gen) / mtp_steps,
                    eng.cfg.mtp_device_chain ? 1 : 0, eng.eff_mtp_vocab_cut(),
                    static_cast<unsigned long long>(eng.spec_stats.copy_steps),
                    static_cast<unsigned long long>(eng.spec_stats.copy_accepted),
                    static_cast<unsigned long long>(eng.spec_stats.copy_drafted),
                    static_cast<unsigned long long>(eng.spec_stats.h1_cuts),
                    static_cast<unsigned long long>(eng.spec_stats.h1_rows_saved));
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
        if (eng.loop_b5.active && (eng.loop_b5_stat_t1 + eng.loop_b5_stat_t2 > 0)) {
            const uint64_t tot_l = eng.loop_b5_stat_t1 + eng.loop_b5_stat_t2;
            fprintf(stderr,
                    "[loop-b5:%s] T1=%llu T2=%llu (loop_rate=%.1f%%, tau=%.2f, stochastic=%d, sparse_p2=%d, p2_rows_saved=%llu)\n",
                    tag.c_str(), (unsigned long long)eng.loop_b5_stat_t1, (unsigned long long)eng.loop_b5_stat_t2,
                    100.0 * static_cast<double>(eng.loop_b5_stat_t2) / static_cast<double>(tot_l),
                    eng.cfg.loop_b5_tau_halt, eng.cfg.loop_b5_stochastic ? 1 : 0,
                    eng.cfg.loop_b5_sparse_p2 ? 1 : 0, (unsigned long long)eng.loop_b5_stat_p2_rows_saved);
        }
        if (eng.cfg.event_profile && eng.ev_prof.calls > 0) {
            double c = static_cast<double>(eng.ev_prof.calls);
            double mc = static_cast<double>(std::max(1, eng.ev_prof.mtp_calls));
            fprintf(stderr,
                    "[evprof:%s (%d calls, graphs=ON)] step=%.2fms | emb=%.2f front=%.2f rot_rt=%.2f vram_ex=%.2f "
                    "wait_gu=%.2f ram_gu=%.2f wait_dn=%.2f ram_dn=%.2f promo=%.2f tail=%.2f unemb=%.2f | "
                    "mtp_abs=%.2f mtp_draft=%.2f | nr_hist=[0:%llu,1:%llu,2:%llu,3:%llu,4+:%llu]\n",
                    tag.c_str(), eng.ev_prof.calls, eng.ev_prof.host_total_ms / c,
                    eng.ev_prof.embed_ms / c, eng.ev_prof.front_ms / c, eng.ev_prof.rot_route_ms / c,
                    eng.ev_prof.vram_moe_ms / c, eng.ev_prof.stall_gu_ms / c, eng.ev_prof.ram_gu_ms / c,
                    eng.ev_prof.stall_dn_ms / c, eng.ev_prof.ram_dn_ms / c, eng.ev_prof.promo_ms / c,
                    eng.ev_prof.tail_ms / c, eng.ev_prof.unembed_ms / c,
                    eng.ev_prof.mtp_abs_ms / mc, eng.ev_prof.mtp_draft_ms / mc,
                    (unsigned long long)eng.ev_prof.nr_hist[0], (unsigned long long)eng.ev_prof.nr_hist[1],
                    (unsigned long long)eng.ev_prof.nr_hist[2], (unsigned long long)eng.ev_prof.nr_hist[3],
                    (unsigned long long)(eng.ev_prof.nr_hist[4] + eng.ev_prof.nr_hist[5] + eng.ev_prof.nr_hist[6] + eng.ev_prof.nr_hist[7]));
        }
    };

    auto run_once = [&](bool use_mtp, const std::string& tag, const std::string& logit_out, std::vector<int>& out_gen, bool save_ckpt = false) {
        eng.cfg.enable_mtp = use_mtp;
        std::vector<float> logits(logit_out.empty() ? 0 : InklingEngine::UNPADDED_VOCAB);
        eng.prof.reset();
        eng.ev_prof.reset();
        eng.loop_b5_stat_t1 = 0;
        eng.loop_b5_stat_t2 = 0;
        eng.loop_b5_stat_p2_rows_saved = 0;
        eng.spec_stats.reset();
        eng.suffix_policy.reset();
        eng.expert_store.stat_vram_hits = 0;
        eng.expert_store.stat_ram_misses = 0;
        eng.expert_store.stat_h2d_bytes = 0;
        eng.expert_store.stat_swaps = 0;
        eng.expert_store.stat_la_prefetched = 0;
        eng.expert_store.stat_la_hits = 0;
        eng.expert_store.stat_gpu_route_layers = 0;
        eng.expert_store.stat_gpu_route_mismatches = 0;
        eng.expert_store.stat_nvme_reads = 0;
        eng.expert_store.stat_nvme_bytes = 0;

        uint64_t skv_h0 = 0, skv_m0 = 0, skv_ov0 = 0, skv_b0 = 0;
        if (eng.shadow_kv_active) {
            eng.shadow_kv.sync_stats(eng.compute_stream);
            skv_h0 = eng.shadow_kv.stat_hits; skv_m0 = eng.shadow_kv.stat_misses;
            skv_ov0 = eng.shadow_kv.stat_overflow_pages; skv_b0 = eng.shadow_kv.stat_h2d_bytes;
        }
        auto t_pf0 = std::chrono::steady_clock::now();
        int cur = eng.prefill(prompt, logit_out.empty() ? nullptr : logits.data());
        last_first_pred = cur;
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        fprintf(stderr, "[bench:%s] PREFILL %zu tokens in %.3fs -> %.1f tok/s | first_pred=%d",
                tag.c_str(), prompt.size(), pf_s, prompt.size() / std::max(pf_s, 1e-6), cur);
        if (eng.expert_store.stat_nvme_reads > 0) {
            fprintf(stderr, " | nvme=%llu (%.2fGB)",
                    (unsigned long long)eng.expert_store.stat_nvme_reads,
                    eng.expert_store.stat_nvme_bytes / 1e9);
        }
        if (eng.shadow_kv_active) {
            eng.shadow_kv.sync_stats(eng.compute_stream);
            const uint64_t dh = eng.shadow_kv.stat_hits - skv_h0;
            const uint64_t dm = eng.shadow_kv.stat_misses - skv_m0;
            const uint64_t dov = eng.shadow_kv.stat_overflow_pages - skv_ov0;
            const uint64_t db = eng.shadow_kv.stat_h2d_bytes - skv_b0;
            const double hp = (dh + dm > 0) ? (100.0 * dh / (dh + dm)) : 100.0;
            fprintf(stderr, " | skv_pf: hit=%.1f%% miss=%llu ovf=%llu h2d=%.1fMB all_res=%d",
                    hp, (unsigned long long)dm, (unsigned long long)dov, db / double(1 << 20),
                    eng.shadow_kv.is_all_resident(0) ? 1 : 0);
        }
        fprintf(stderr, "\n");
        if (eng.cfg.profile && eng.prof.calls > 0) {
            double c = static_cast<double>(eng.prof.calls);
            fprintf(stderr,
                    "  [pf-prof:%s (%d chunks)] chunk=%.1fms | dense=%.1f attn=%.1f sconv=%.1f rtr=%.1f stage=%.1f ex=%.1f unemb=%.1f\n",
                    tag.c_str(), eng.prof.calls, eng.prof.total_ms / c, eng.prof.dense_ms / c, eng.prof.attn_ms / c,
                    eng.prof.sconv_ar_ms / c, eng.prof.router_ms / c, eng.prof.expert_stage_ms / c,
                    eng.prof.expert_compute_ms / c, eng.prof.unembed_ms / c);
        }
        if (!logit_out.empty()) {
            std::ofstream ofs(logit_out, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
            fprintf(stderr, "[bench:%s] Saved %zu float32 logits -> %s\n", tag.c_str(), logits.size(), logit_out.c_str());
        }
        if (save_ckpt) {
            eng.save_prompt_checkpoint(prompt);
        }
        run_decode_only(use_mtp, tag, cur, out_gen);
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
            for (int d : {4, 5, 7}) {
                mtp_depth = d;
                for (float c : {0.35f, 0.45f, 0.55f, 0.65f}) {
                    eng.cfg.mtp_stop_conf = c;
                    std::vector<int> cg_gen;
                    char lbl[32];
                    snprintf(lbl, sizeof(lbl), "CONF-%.2f-d%d", c, d);
                    run_once(true, lbl, "", cg_gen);
                    fprintf(stderr, "[PARITY-%s] %s\n", lbl, (cg_gen == raw_gen) ? "EXACT" : "MISMATCH");
                }
            }
            eng.cfg.mtp_stop_conf = saved_c;
        }
        if (lookahead_sweep) {
            int saved_la = eng.cfg.lookahead_max;
            int saved_l2 = eng.cfg.l2_prefetch;
            for (int d : {3, 4}) {
                mtp_depth = d;
                for (int la : {0, 1, 2, 3, 4}) {
                    eng.cfg.lookahead_max = la;
                    std::vector<int> la_gen;
                    run_once(true, "LA-" + std::to_string(la) + "-d" + std::to_string(d), "", la_gen);
                    fprintf(stderr, "[PARITY-LA%d-d%d] %s\n", la, d, (la_gen == raw_gen) ? "EXACT" : "MISMATCH");
                }
            }
            eng.cfg.lookahead_max = 0;
            eng.cfg.l2_prefetch = 0;
            mtp_depth = 3;
            {
                std::vector<int> l2_gen;
                run_once(true, "L2OFF-d3", "", l2_gen);
                fprintf(stderr, "[PARITY-L2OFF-d3] %s\n", (l2_gen == raw_gen) ? "EXACT" : "MISMATCH");
            }
            eng.cfg.l2_prefetch = saved_l2;
            eng.cfg.lookahead_max = saved_la;
        }
    } else if (!bench_ctx_suite.empty()) {
        std::vector<int> base_prompt = prompt;
        std::vector<int> ctx_lens = parse_ids(bench_ctx_suite);
        for (size_t ci = 0; ci < ctx_lens.size(); ++ci) {
            const int clen = ctx_lens[ci];
            if (clen <= 0 || clen > cfg.max_context - 8) continue;
            prompt.clear();
            prompt.reserve(clen);
            while (static_cast<int>(prompt.size()) < clen) {
                for (int x : base_prompt) {
                    prompt.push_back(x);
                    if (static_cast<int>(prompt.size()) >= clen) break;
                }
            }
            const bool is_last = (ci + 1 == ctx_lens.size());
            std::vector<int> tmp_gen;
            run_once(cfg.enable_mtp, "CTX-" + std::to_string(clen), "", tmp_gen, decode_sweep && is_last);
            generated = tmp_gen;
        }
    } else {
        run_once(cfg.enable_mtp, cfg.enable_mtp ? "MTP" : "RAW", dump_logits, generated, decode_sweep);
    }

    if (decode_sweep && last_first_pred >= 0) {
        struct SweepCfg { const char* name; bool mtp; int depth; bool h1; int la; bool dyn; };
        const SweepCfg cfgs[] = {
            {"SW-d2-h0-la0-dy0", true,  2, false, 0, false},
            {"SW-d3-h0-la0-dy0", true,  3, false, 0, false},
            {"SW-d4-h0-la0-dy0", true,  4, false, 0, false},
            {"SW-d5-h0-la0-dy0", true,  5, false, 0, false},
            {"SW-d3-h0-la2-dy0", true,  3, false, 2, false},
            {"SW-d4-h0-la2-dy0", true,  4, false, 2, false},
            {"SW-d3-h1-la0-dy0", true,  3, true,  0, false},
            {"SW-d4-h1-la0-dy0", true,  4, true,  0, false},
            {"SW-d3-h1-la2-dy0", true,  3, true,  2, false},
            {"SW-d4-h1-la2-dy0", true,  4, true,  2, false},
            {"SW-d4-h0-la2-dy1", true,  4, false, 2, true},
            {"SW-RAW-la0-dy0",   false, 0, false, 0, false},
        };
        const bool saved_mtp = cfg.enable_mtp;
        const int saved_depth = mtp_depth;
        const bool saved_h1 = eng.cfg.h1_enable;
        const int saved_la = eng.cfg.lookahead_max;
        const bool saved_dyn = eng.cfg.enable_dyn_cache;
        int ckpt_idx = -1;
        for (int i = 0; i < InklingEngine::kPromptCkptCap; ++i) {
            if (eng.prompt_ckpts[i].valid && eng.prompt_ckpts[i].pos == static_cast<int>(prompt.size())) {
                ckpt_idx = i;
                break;
            }
        }
        if (ckpt_idx >= 0) {
            fprintf(stderr, "\n[decode-sweep] Sweeping %zu decode configs at ctx=%zu via checkpoint rollback #%d...\n",
                    sizeof(cfgs) / sizeof(cfgs[0]), prompt.size(), ckpt_idx);
            for (const auto& sc : cfgs) {
                if (sc.mtp && !saved_mtp) continue;
                eng.cfg.enable_mtp = saved_mtp;
                eng.restore_prompt_checkpoint(ckpt_idx);
                mtp_depth = sc.depth;
                eng.cfg.h1_enable = sc.h1;
                eng.cfg.lookahead_max = sc.la;
                eng.cfg.enable_dyn_cache = sc.dyn;
                std::vector<int> sw_gen;
                run_decode_only(sc.mtp, sc.name, last_first_pred, sw_gen);
                const bool exact = (sw_gen == generated);
                fprintf(stderr, "  [sweep-parity:%s] %s\n", sc.name, exact ? "EXACT" : "DIFF");
            }
        } else {
            fprintf(stderr, "[decode-sweep] WARNING: no valid checkpoint found for ctx=%zu\n", prompt.size());
        }
        eng.cfg.enable_mtp = saved_mtp;
        mtp_depth = saved_depth;
        eng.cfg.h1_enable = saved_h1;
        eng.cfg.lookahead_max = saved_la;
        eng.cfg.enable_dyn_cache = saved_dyn;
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
