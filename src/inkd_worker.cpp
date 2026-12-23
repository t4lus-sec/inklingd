// inkd_worker: Persistent resident Blackwell sm_120a Inkling-2-Small inference worker
// with 100% exact multi-turn KV prefix caching, Block-7 MTP streaming, and stochastic top-p fallback.
#include "inkling_engine.hpp"
#include "slot_prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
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

static std::vector<int> parse_csv_ids(const std::string& s) {
    std::vector<int> out;
    out.reserve(s.size() / 4 + 16);
    int cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

static std::vector<uint64_t> parse_csv_u64(const std::string& s) {
    std::vector<uint64_t> out;
    uint64_t cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10ull + static_cast<uint64_t>(c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

static int sample_top_p(const std::vector<float>& logits, float temp, float top_p, std::mt19937_64& rng) {
    const int V = static_cast<int>(logits.size());
    if (temp <= 1e-5f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    const float inv_t = 1.0f / temp;
    // Fast candidate filter: anything > 18 nats below max has exp(-18) < 1.5e-8
    std::vector<std::pair<float, int>> cands;
    cands.reserve(256);
    double sum_all = 0.0;
    for (int i = 0; i < V; ++i) {
        float d = (logits[i] - max_l) * inv_t;
        if (d > -18.0f) {
            float p = std::exp(d);
            cands.emplace_back(p, i);
            sum_all += p;
        }
    }
    if (cands.empty()) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double cutoff = std::min(1.0, std::max(1e-6, static_cast<double>(top_p))) * sum_all;
    double acc = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
        acc += cands[keep].first;
        if (acc >= cutoff) {
            keep++;
            break;
        }
    }
    if (keep == 0) keep = 1;
    std::uniform_real_distribution<double> uni(0.0, acc);
    double r = uni(rng);
    double cur = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        cur += cands[i].first;
        if (r <= cur) return cands[i].second;
    }
    return cands[keep - 1].second;
}

static float calc_logprob_at_temp(const std::vector<float>& logits, int tok, float temp) {
    const int V = static_cast<int>(logits.size());
    if (tok < 0 || tok >= V) return -INFINITY;
    const double eff_t = (temp > 1e-5f) ? static_cast<double>(temp) : 1.0;
    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        const double d = (static_cast<double>(logits[i]) - static_cast<double>(max_l)) / eff_t;
        if (d > -88.0) sum_exp += std::exp(d);
    }
    const double dl = (static_cast<double>(logits[tok]) - static_cast<double>(max_l)) / eff_t;
    return static_cast<float>(dl - std::log(sum_exp));
}

struct RepeatLoopHit {
    bool found = false;
    size_t period = 0;
    size_t reps = 0;
    bool ngram = false;
};

static RepeatLoopHit detect_repeat_loop(
    const std::vector<int>& emitted,
    size_t cycle_start_idx = 0,
    size_t ngram_start_idx = 0,
    bool in_tool_call = false
) {
    RepeatLoopHit hit;
    if (emitted.size() <= cycle_start_idx) return hit;
    const size_t n = emitted.size() - cycle_start_idx;
    const int* data = emitted.data() + cycle_start_idx;
    if (n < 64) return hit;

    // 1) Exact contiguous periodic cycle check across ALL periods P in [1..512].
    //    Requires bit-for-bit identical consecutive copies (ZERO differing IDs/args),
    //    so legitimate batched tool calls with distinct IDs/arguments NEVER match.
    //    Fast O(1) filter on last token skips >99% of candidate periods.
    const size_t min_cycle_reps = in_tool_call ? 5 : 4;
    const size_t max_p = std::min<size_t>(512, n / min_cycle_reps);
    const int last_tok = data[n - 1];
    for (size_t p = 1; p <= max_p; ++p) {
        if (data[n - 1 - p] != last_tok) continue;
        size_t min_reps, min_span;
        if (in_tool_call) {
            min_reps = (p <= 3) ? ((96 + p - 1) / p) : (p <= 15 ? 8 : 5);
            min_span = (p <= 3) ? 96 : (p <= 15 ? 128 : 192);
        } else {
            min_reps = (p <= 3) ? ((64 + p - 1) / p) : (p <= 15 ? 6 : 4);
            min_span = (p <= 3) ? 64 : (p <= 15 ? 96 : 128);
        }
        const size_t req_reps = std::max(min_reps, (min_span + p - 1) / p);
        if (n < p * req_reps) continue;
        const size_t need_cmp = p * (req_reps - 1);
        bool match = true;
        for (size_t i = 0; i < need_cmp; ++i) {
            if (data[n - 1 - i] != data[n - 1 - p - i]) {
                match = false;
                break;
            }
        }
        if (match) {
            hit.found = true;
            hit.period = p;
            hit.reps = req_reps;
            hit.ngram = false;
            return hit;
        }
    }

    // 2) Long-block near-periodic n-gram check — STRICTLY disabled inside tool calls,
    //    and scoped strictly to the current thinking/text block (never across tool batches).
    //    Requires 8 occurrences of the exact same 64-token block (512+ identical tokens)
    //    within 4096 tokens so normal checklists/enumerations never false-positive.
    if (!in_tool_call && emitted.size() > ngram_start_idx) {
        const size_t ng_n = emitted.size() - ngram_start_idx;
        const int* ng_data = emitted.data() + ngram_start_idx;
        constexpr size_t kNgram = 64;
        constexpr size_t kMinOccur = 8;
        if (ng_n >= kNgram * kMinOccur) {
            const size_t win_begin = (ng_n > 4096) ? (ng_n - 4096) : 0;
            const int* needle = ng_data + (ng_n - kNgram);
            const int head0 = needle[0];
            const int tail0 = needle[kNgram - 1];
            size_t count = 1;
            size_t pos = ng_n - kNgram;
            while (pos > win_begin) {
                pos--;
                if (ng_data[pos] == head0 && ng_data[pos + kNgram - 1] == tail0) {
                    if (std::memcmp(ng_data + pos, needle, kNgram * sizeof(int)) == 0) {
                        count++;
                        if (count >= kMinOccur) {
                            hit.found = true;
                            hit.period = kNgram;
                            hit.reps = count;
                            hit.ngram = true;
                            return hit;
                        }
                        if (pos <= win_begin + kNgram - 1) break;
                        pos -= (kNgram - 1);
                    }
                }
            }
        }
    }
    return hit;
}

// Inkling-2 special control token IDs (verified against tokenizer.json)
static constexpr int kTokUserMsg         = 200000; // <|message_user|>
static constexpr int kTokModelMsg        = 200001; // <|message_model|>
static constexpr int kTokContentText     = 200004; // <|content_text|>
static constexpr int kTokContentImage    = 200005; // <|content_image|>
static constexpr int kTokContentThink    = 200008; // <|content_thinking|>
static constexpr int kTokEndMsg          = 200010; // <|end_message|>
static constexpr int kTokContentToolJson = 200049; // <|content_invoke_tool_json|>
static constexpr int kTokContentToolText = 200057; // <|content_invoke_tool_text|>

struct BankSession {
    enum class Phase { IDLE = 0, PREFILLING = 1, DECODING = 2 };
    bool active = false;
    Phase phase = Phase::IDLE;
    int bank = 0;
    int max_tokens = 2048;
    int eos_id = 200006;
    float temp = 0.0f;
    float top_p = 0.95f;
    uint64_t seed = 42;
    std::mt19937_64 rng;
    bool use_mtp_now = false;
    bool use_mtp_sampled = false;
    bool need_logits = false;
    bool pin_ckpt = false;

    std::vector<int> prompt;
    std::vector<PendingImageSpan> req_img_spans;
    std::vector<ImageSpanMeta> req_img_metas;

    // Prefill state
    bool cache_hit = false;
    std::string cache_src;
    size_t cached_n = 0;
    size_t lcp_live = 0;
    size_t live_len = 0;
    std::vector<int> prefill_toks;
    bool prefill_append_mode = false;
    size_t prefill_off = 0;
    size_t prefill_auto_ckpt_off = 0;
    bool prefill_auto_ckpt_pin = false;
    bool prefill_auto_ckpt_done = false;
    bool used_skip_mtp = false;
    std::chrono::steady_clock::time_point t_pf0;
    double pf_ms = 0.0;
    uint64_t pf_exp_h2d = 0;
    uint64_t pf_slab_h2d = 0;

    // Decode state
    int cur = 0;
    std::vector<int> emitted;
    int mtp_steps = 0;
    int break_steps_left = 0;
    bool in_thinking = false;
    bool in_tool_call = false;
    bool forced_think_exit = false;
    bool forbid_think_next = false;
    size_t rep_scan_start = 0;
    size_t ngram_scan_start = 0;
    std::chrono::steady_clock::time_point t_dec0;
    uint64_t g_hits = 0, g_misses = 0, g_h2d = 0, g_swaps = 0, g_la_pf = 0, g_la_ht = 0;
    uint64_t skv_hits0 = 0, skv_misses0 = 0, skv_ovf0 = 0, skv_h2d0 = 0;
    uint64_t skv_dec_hits0 = 0, skv_dec_misses0 = 0;
    SpecStats spec_acc{};

    void reset() {
        *this = BankSession{};
    }

    void track_block_tok(int tid, size_t next_idx) {
        if (tid == kTokContentThink) {
            in_thinking = true;
            in_tool_call = false;
            ngram_scan_start = next_idx;
        } else if (tid == kTokContentToolJson || tid == kTokContentToolText) {
            in_thinking = false;
            in_tool_call = true;
            ngram_scan_start = next_idx;
        } else if (tid == kTokContentText || tid == kTokEndMsg) {
            in_thinking = false;
            in_tool_call = false;
            ngram_scan_start = next_idx;
        }
    }
};

int main(int argc, char** argv) {
    static_assert(sizeof(int) == 4, "GEN_BIN expects 32-bit int");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    EngineConfig cfg;
    cfg.model_dir = "/mnt/nvme/models/Inkling-2-Small-EXL3-2.55bpw";
    cfg.vram_expert_gib = 0.0;  // Default auto: pack max EXL3 experts into VRAM leaving cfg.vram_headroom_gib (0.60 GiB) headroom!
    int mtp_depth = 6;
    bool mtp_greedy_mode = true; // Use fast Block-7 MTP greedy even when temp>0 unless --strict-temp 1 is passed
    std::string kv_cache_file;
    int last_saved_bank0_pos = 0;
    int max_disk_bank0_pos = 0;
    bool bank0_kv_save_pending = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") cfg.model_dir = next();
        else if (a == "--max-context") cfg.max_context = std::stoi(next());
        else if (a == "--kv-init-context") cfg.kv_init_context = std::stoi(next());
        else if (a == "--scratch-context") cfg.scratch_context = std::stoi(next());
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
        else if (a == "--shared-experts") cfg.shared_experts_path = next();
        else if (a == "--steer-vec") cfg.steer_vec_path = next();
        else if (a == "--steer-scale") cfg.steer_scale = std::stof(next());
        else if (a == "--steer-l0") cfg.steer_l0 = std::stoi(next());
        else if (a == "--steer-l1") cfg.steer_l1 = std::stoi(next());
        else if (a == "--steer-mode") cfg.steer_mode = std::stoi(next());
        else if (a == "--shared-fmt") cfg.shared_fmt = parse_fmt(next());
        else if (a == "--mtp-stop-conf") cfg.mtp_stop_conf = std::stof(next());
        else if (a == "--mtp-ze-tau") cfg.mtp_ze_tau = std::stof(next());
        else if (a == "--mtp-ze-cum") cfg.mtp_ze_cum_min = std::stof(next());
        else if (a == "--mtp-min-depth") cfg.mtp_min_depth = std::stoi(next());
        else if (a == "--mtp-draft-temp-scale") cfg.mtp_draft_temp_scale = std::stof(next());
        else if (a == "--suffix-draft") cfg.suffix_draft = (std::stoi(next()) != 0);
        else if (a == "--batch-suffix-draft") cfg.batch_suffix_draft = (std::stoi(next()) != 0);
        else if (a == "--batch-spec-depth") cfg.batch_spec_depth = std::stoi(next());
        else if (a == "--h1") cfg.h1_enable = (std::stoi(next()) != 0);
        else if (a == "--h1-theta") cfg.h1_theta = std::stod(next());
        else if (a == "--h1-ram-ms") cfg.h1_ram_ms = std::stod(next());
        else if (a == "--hot-map") cfg.hot_map_path = next();
        else if (a == "--dsa-weights") cfg.dsa_weights_path = next();
        else if (a == "--dsa-topk") cfg.dsa_topk = std::stoi(next());
        else if (a == "--dsa-virt-c") cfg.dsa_virt_c = std::stof(next());
        else if (a == "--kv-fp8") cfg.kv_fp8 = (std::stoi(next()) != 0);
        else if (a == "--shadow-kv") cfg.shadow_kv = (std::stoi(next()) != 0);
        else if (a == "--shadow-kv-cache-tokens") cfg.shadow_kv_cache_tokens = std::stoi(next());
        else if (a == "--scratch-shadow-cache-tokens") cfg.scratch_shadow_cache_tokens = std::stoi(next());
        else if (a == "--shadow-kv-admit") cfg.shadow_kv_admit_mode = std::stoi(next());
        else if (a == "--shadow-kv-max-promote") cfg.shadow_kv_max_promote = std::stoi(next());
        else if (a == "--threads") cfg.load_threads = std::stoi(next());
        else if (a == "--dyn-cache") cfg.enable_dyn_cache = (std::stoi(next()) != 0);
        else if (a == "--graphs") cfg.enable_graphs = (std::stoi(next()) != 0);
        else if (a == "--lookahead-max" || a == "--lookahead") cfg.lookahead_max = std::stoi(next());
        else if (a == "--lookahead-min-layer") cfg.lookahead_min_layer = std::stoi(next());
        else if (a == "--l2-prefetch") cfg.l2_prefetch = std::stoi(next());
        else if (a == "--l2-prefetch-mib") cfg.l2_prefetch_mib = std::stoi(next());
        else if (a == "--moe-spin-us") cfg.moe_spin_us = std::stoi(next());
        else if (a == "--gpu-route") cfg.gpu_route = parse_gpu_route(next());
        else if (a == "--strict-temp") mtp_greedy_mode = (std::stoi(next()) == 0);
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
        else if (a == "--num-slots" || a == "--max-slots") cfg.num_slots = std::stoi(next());
        else if (a == "--elastic-bank1-max-slots") cfg.elastic_bank1_max_slots = std::stoi(next());
        else if (a == "--elastic-bank1-total-context") cfg.elastic_bank1_total_context = std::stoi(next());
        else if (a == "--elastic-bank1-init-ring") cfg.elastic_bank1_init_ring = std::stoi(next());
        else if (a == "--kv-cache-file") kv_cache_file = next();
    }

    InklingEngine eng;
    eng.init(cfg);

    SlotPrefixCache slot_cache;
    slot_cache.init(eng.num_slots, static_cast<size_t>(eng.kv_init_ring));
    SlotPrefixCache scratch_slot_cache;
    if (eng.has_elastic_bank1()) {
        scratch_slot_cache.init(eng.elastic_b1.max_slots, static_cast<size_t>(eng.elastic_b1.total_context));
    } else if (eng.has_scratch_bank()) {
        scratch_slot_cache.init(1, static_cast<size_t>(eng.scratch_context_limit));
    }
    if (!kv_cache_file.empty() && eng.num_slots == 1 && eng.shadow_kv_active) {
        std::vector<int> loaded_toks;
        std::vector<ImageSpanMeta> loaded_spans;
        size_t loaded_bytes = 0;
        double loaded_ms = 0.0;
        if (eng.load_bank0_kv_cache(kv_cache_file, loaded_toks, loaded_spans, &loaded_bytes, &loaded_ms)) {
            slot_cache.tokens[0] = std::move(loaded_toks);
            slot_cache.img_spans[0] = std::move(loaded_spans);
            slot_cache.touch(0);
            last_saved_bank0_pos = eng.slot_pos[0];
            max_disk_bank0_pos = std::max(max_disk_bank0_pos, last_saved_bank0_pos);
        }
    }
    auto save_bank0_kv_now = [&](const std::string& dst_path, size_t* out_b, double* out_ms, int* out_pos, bool allow_shrink = false) -> bool {
        if (dst_path.empty() || cfg.num_slots != 1 || !eng.bank_shadow_kv_active(0)) return false;
        const int prev_b = eng.active_kv_bank;
        if (eng.has_elastic_bank1() && eng.active_kv_bank != 0) eng.switch_kv_bank(0);
        const int b0_pos = eng.bank_slot_pos0(0);
        if (b0_pos <= 0 || static_cast<int>(slot_cache.tokens[0].size()) != b0_pos) {
            if (eng.has_elastic_bank1() && eng.active_kv_bank != prev_b) eng.switch_kv_bank(prev_b);
            return false;
        }
        if (!allow_shrink && max_disk_bank0_pos > 0 && b0_pos < (max_disk_bank0_pos / 2) && b0_pos < 65536) {
            fprintf(stderr,
                    "[inkd-kv-disk] Refusing to clobber %s (on-disk pos=%d) with small Bank-0 pos=%d\n",
                    dst_path.c_str(), max_disk_bank0_pos, b0_pos);
            if (eng.has_elastic_bank1() && eng.active_kv_bank != prev_b) eng.switch_kv_bank(prev_b);
            return false;
        }
        bool ok = false;
        if (eng.save_bank0_kv_cache(dst_path, slot_cache.tokens[0], slot_cache.img_spans[0], out_b, out_ms)) {
            last_saved_bank0_pos = b0_pos;
            max_disk_bank0_pos = allow_shrink ? b0_pos : std::max(max_disk_bank0_pos, b0_pos);
            if (out_pos) *out_pos = b0_pos;
            ok = true;
        }
        if (eng.has_elastic_bank1() && eng.active_kv_bank != prev_b) eng.switch_kv_bank(prev_b);
        return ok;
    };
    std::vector<PendingImageSpan> staged_img_spans;
    std::vector<float> logits(InklingEngine::UNPADDED_VOCAB);
    BankSession bank_sessions[2];

    auto finalize_bank_session = [&](BankSession& sess, const std::string& finish_reason, const std::string& log_reason) -> double {
        const double dec_ms = (sess.phase == BankSession::Phase::DECODING)
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sess.t_dec0).count()
            : 0.0;
        const char* shown_reason = log_reason.empty() ? finish_reason.c_str() : log_reason.c_str();
        if (sess.cache_hit) {
            fprintf(stderr,
                    "[inkd-worker] req done [b%d]: prompt=%zu (hit=%zu [%s], %.1fms) | gen=%zu tok in %.2fs (%.1f tok/s, mtp_steps=%d, reason=%s)"
                    " | copy=%llu(%llu/%llu) h1_cuts=%llu(saved=%llu)",
                    sess.bank,
                    sess.prompt.size(), sess.cached_n, sess.cache_src.c_str(), sess.pf_ms,
                    sess.emitted.size(), dec_ms / 1000.0,
                    sess.emitted.size() / std::max(dec_ms / 1000.0, 1e-6),
                    sess.mtp_steps, shown_reason,
                    static_cast<unsigned long long>(sess.spec_acc.copy_steps),
                    static_cast<unsigned long long>(sess.spec_acc.copy_accepted),
                    static_cast<unsigned long long>(sess.spec_acc.copy_drafted),
                    static_cast<unsigned long long>(sess.spec_acc.h1_cuts),
                    static_cast<unsigned long long>(sess.spec_acc.h1_rows_saved));
        } else {
            fprintf(stderr,
                    "[inkd-worker] req done [b%d]: prompt=%zu (hit=0 lcp=%zu/%zu, %.1fms) | gen=%zu tok in %.2fs (%.1f tok/s, mtp_steps=%d, reason=%s)"
                    " | copy=%llu(%llu/%llu) h1_cuts=%llu(saved=%llu)",
                    sess.bank,
                    sess.prompt.size(), sess.lcp_live, sess.live_len, sess.pf_ms,
                    sess.emitted.size(), dec_ms / 1000.0,
                    sess.emitted.size() / std::max(dec_ms / 1000.0, 1e-6),
                    sess.mtp_steps, shown_reason,
                    static_cast<unsigned long long>(sess.spec_acc.copy_steps),
                    static_cast<unsigned long long>(sess.spec_acc.copy_accepted),
                    static_cast<unsigned long long>(sess.spec_acc.copy_drafted),
                    static_cast<unsigned long long>(sess.spec_acc.h1_cuts),
                    static_cast<unsigned long long>(sess.spec_acc.h1_rows_saved));
        }
        if (eng.shadow_kv_active) {
            eng.shadow_kv.sync_stats(eng.compute_stream);
            const uint64_t dh   = (eng.shadow_kv.stat_hits >= sess.skv_hits0) ? (eng.shadow_kv.stat_hits - sess.skv_hits0) : eng.shadow_kv.stat_hits;
            const uint64_t dm   = (eng.shadow_kv.stat_misses >= sess.skv_misses0) ? (eng.shadow_kv.stat_misses - sess.skv_misses0) : eng.shadow_kv.stat_misses;
            const uint64_t dov  = (eng.shadow_kv.stat_overflow_pages >= sess.skv_ovf0) ? (eng.shadow_kv.stat_overflow_pages - sess.skv_ovf0) : eng.shadow_kv.stat_overflow_pages;
            const uint64_t dh2d = (eng.shadow_kv.stat_h2d_bytes >= sess.skv_h2d0) ? (eng.shadow_kv.stat_h2d_bytes - sess.skv_h2d0) : eng.shadow_kv.stat_h2d_bytes;
            const uint64_t dech = (eng.shadow_kv.stat_hits >= sess.skv_dec_hits0) ? (eng.shadow_kv.stat_hits - sess.skv_dec_hits0) : 0ull;
            const uint64_t decm = (eng.shadow_kv.stat_misses >= sess.skv_dec_misses0) ? (eng.shadow_kv.stat_misses - sess.skv_dec_misses0) : 0ull;
            const double hit_pct = (dh + dm > 0) ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm)) : 100.0;
            const double dec_hit_pct = (dech + decm > 0) ? (100.0 * static_cast<double>(dech) / static_cast<double>(dech + decm)) : 100.0;
            fprintf(stderr, " | skv_hit=%.1f%%(dec=%.1f%%) miss=%llu ovf=%llu h2d=%.1fMB",
                    hit_pct, dec_hit_pct,
                    static_cast<unsigned long long>(dm),
                    static_cast<unsigned long long>(dov),
                    static_cast<double>(dh2d) / double(1ull << 20));
        }
        const uint64_t gd_tot = sess.g_hits + sess.g_misses;
        if (gd_tot > 0) {
            const double vh = 100.0 * static_cast<double>(sess.g_hits) / static_cast<double>(gd_tot);
            fprintf(stderr, " | vram_hit=%.1f%% h2d=%.1fGB swaps=%llu pf_h2d=%.1fGB pf_slab=%.1fGB",
                    vh, static_cast<double>(sess.g_h2d) / 1e9,
                    static_cast<unsigned long long>(sess.g_swaps),
                    static_cast<double>(sess.pf_exp_h2d) / 1e9,
                    static_cast<double>(sess.pf_slab_h2d) / 1e9);
        } else if (sess.pf_exp_h2d > 0 || sess.pf_slab_h2d > 0) {
            fprintf(stderr, " | pf_h2d=%.1fGB pf_slab=%.1fGB",
                    static_cast<double>(sess.pf_exp_h2d) / 1e9,
                    static_cast<double>(sess.pf_slab_h2d) / 1e9);
        }
        if (eng.cfg.lookahead_max > 0 || sess.g_la_pf > 0) {
            const double la_hit_pct = (sess.g_la_pf > 0) ? (100.0 * static_cast<double>(sess.g_la_ht) / static_cast<double>(sess.g_la_pf)) : 0.0;
            const double la_rec_pct = (sess.g_misses > 0) ? (100.0 * static_cast<double>(sess.g_la_ht) / static_cast<double>(sess.g_misses)) : 0.0;
            fprintf(stderr, " | la_hit=%.1f%% (%llu/%llu) la_rec=%.1f%%",
                    la_hit_pct, static_cast<unsigned long long>(sess.g_la_ht),
                    static_cast<unsigned long long>(sess.g_la_pf), la_rec_pct);
        }
        fprintf(stderr, "\n");
        if (!kv_cache_file.empty() && sess.bank == 0 && eng.num_slots == 1 && eng.shadow_kv_active) {
            const size_t new_pf_toks = (sess.prompt.size() > sess.cached_n) ? (sess.prompt.size() - sess.cached_n) : 0ul;
            const int cur_b0_pos = eng.slot_pos[0];
            const bool big_prefill = (new_pf_toks >= 16384);
            const bool big_growth = (cur_b0_pos >= 16384 && (cur_b0_pos - last_saved_bank0_pos) >= 32768);
            if (big_prefill || big_growth) {
                bank0_kv_save_pending = true;
            }
        }
        sess.reset();
        return dec_ms;
    };

    if (eng.has_elastic_bank1()) {
        fprintf(stdout, "READY %d %d %d %d %d %016llx:%016llx %d\n",
                eng.max_context_limit, eng.num_slots, eng.elastic_b1.total_context,
                eng.elastic_b1.max_slots, eng.elastic_b1.init_ring,
                static_cast<unsigned long long>(eng.model_disk_fingerprint()),
                static_cast<unsigned long long>(eng.adapter_disk_fingerprint()),
                eng.kv_init_ring);
    } else {
        fprintf(stdout, "READY %d %d %d\n", eng.max_context_limit, eng.num_slots, eng.scratch_context_limit);
    }
    fflush(stdout);

    auto stdin_has_data = [](int timeout_ms) -> bool {
        if (std::cin.rdbuf()->in_avail() > 0) return true;
        pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, timeout_ms);
        return (rc > 0) && ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0);
    };

    std::string line;
    while (true) {
        if (bank0_kv_save_pending && !kv_cache_file.empty() && !bank_sessions[0].active && !bank_sessions[1].active) {
            // Defer 5-9 GiB NVMe KV flush until worker stdin is genuinely idle for 2.0s (0 ms user TTFT stall!).
            if (!stdin_has_data(/*timeout_ms=*/2000)) {
                bank0_kv_save_pending = false;
                try {
                    save_bank0_kv_now(kv_cache_file, nullptr, nullptr, nullptr);
                } catch (const std::exception& e) {
                    fprintf(stderr, "[inkd-kv-disk] Idle auto-save failed: %s\n", e.what());
                }
            }
        }
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "QUIT") {
            if (!kv_cache_file.empty()) {
                try {
                    save_bank0_kv_now(kv_cache_file, nullptr, nullptr, nullptr);
                } catch (const std::exception& e) {
                    fprintf(stderr, "[inkd-kv-disk] Save on QUIT failed: %s\n", e.what());
                }
            }
            fprintf(stdout, "BYE\n");
            fflush(stdout);
            break;
        }
        if (line == "SAVE_KV_CACHE" || line.rfind("SAVE_KV_CACHE ", 0) == 0) {
            try {
                std::string path = (line.size() > 14) ? line.substr(14) : kv_cache_file;
                while (!path.empty() && (path.back() == '\r' || path.back() == '\n' || path.back() == ' ' || path.back() == '\t')) {
                    path.pop_back();
                }
                size_t p0 = 0;
                while (p0 < path.size() && (path[p0] == ' ' || path[p0] == '\t')) ++p0;
                path = path.substr(p0);
                if (path.empty()) throw std::runtime_error("No kv_cache_file configured or provided");
                size_t saved_b = 0;
                double saved_ms = 0.0;
                int saved_pos = 0;
                const bool ok = save_bank0_kv_now(path, &saved_b, &saved_ms, &saved_pos, /*allow_shrink=*/true);
                if (ok && path == kv_cache_file) bank0_kv_save_pending = false;
                fprintf(stdout, "OK_SAVE_KV %d %d %zu %.2f\n", ok ? 1 : 0, saved_pos, saved_b, saved_ms);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("SET_ZE_TAU ", 0) == 0) {
            float t = 0.0f, c = 0.55f;
            std::sscanf(line.c_str() + 11, "%f %f", &t, &c);
            eng.cfg.mtp_ze_tau = t;
            eng.cfg.mtp_ze_cum_min = c;
            fprintf(stdout, "OK_ZE_TAU %.3f %.3f\n", eng.cfg.mtp_ze_tau, eng.cfg.mtp_ze_cum_min);
            fflush(stdout);
            continue;
        }
        if (line == "SHADOW_VIEW_CLEAR") {
            eng.suffix_index.clear_shadow_views();
            fprintf(stdout, "OK_SHADOW_CLEAR\n");
            fflush(stdout);
            continue;
        }
        if (line.rfind("SHADOW_VIEW_BIN ", 0) == 0) {
            try {
                int n_tok = std::stoi(line.substr(16));
                if (n_tok < 0 || n_tok > 262144) throw std::runtime_error("Invalid SHADOW_VIEW_BIN token count");
                std::vector<int> sv(static_cast<size_t>(n_tok));
                if (n_tok > 0) {
                    std::cin.read(reinterpret_cast<char*>(sv.data()), static_cast<std::streamsize>(n_tok * sizeof(int)));
                    if (!std::cin) throw std::runtime_error("EOF reading SHADOW_VIEW_BIN payload");
                }
                eng.suffix_index.add_shadow_view(sv.data(), sv.size());
                fprintf(stdout, "OK_SHADOW_VIEW %d %zu\n", n_tok, eng.suffix_index.shadows.size());
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "RESET") {
            bank_sessions[0].reset();
            bank_sessions[1].reset();
            staged_img_spans.clear();
            eng.clear_pending_img_spans();
            eng.reset_all_banks();
            eng.maybe_shrink_kv_to_init();
            slot_cache.reset_all();
            if (eng.has_scratch_bank() || eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
            last_saved_bank0_pos = 0;
            max_disk_bank0_pos = 0;
            bank0_kv_save_pending = false;
            fprintf(stdout, "OK\n");
            fflush(stdout);
            continue;
        }
        if (line == "KV_FINGERPRINT") {
            fprintf(stdout, "OK_FINGERPRINT %016llx %016llx\n",
                    static_cast<unsigned long long>(eng.model_disk_fingerprint()),
                    static_cast<unsigned long long>(eng.adapter_disk_fingerprint()));
            fflush(stdout);
            continue;
        }
        if (line == "PROMOTE_VRAM" || line.rfind("PROMOTE_VRAM ", 0) == 0) {
            try {
                size_t budget = 0;
                if (line.size() > 13) {
                    budget = static_cast<size_t>(std::stoull(line.substr(13)));
                }
                size_t free_after = 0;
                const size_t promoted = eng.promote_vram_chunks(budget, &free_after);
                fprintf(stdout, "OK_PROMOTE %zu %zu %zu %zu\n",
                        promoted, free_after,
                        eng.expert_store.total_vram_experts,
                        eng.expert_store.total_nvme_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("ELASTIC_ALLOC_SLOT ", 0) == 0) {
            try {
                std::istringstream iss(line.substr(19));
                int slot = 0, min_ring = 0;
                if (!(iss >> slot)) throw std::runtime_error("Malformed ELASTIC_ALLOC_SLOT");
                iss >> min_ring;
                size_t ev_b = 0;
                eng.elastic_bank1_alloc_slot(slot, min_ring, &ev_b);
                fprintf(stdout, "OK_ELASTIC_ALLOC %d %d %d %d %zu %zu\n",
                        slot, eng.elastic_b1.slots[slot].ring,
                        eng.elastic_b1.allocated_slots_count(),
                        eng.elastic_b1.total_ring_tokens(),
                        ev_b, eng.expert_store.total_vram_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("SET_SLOT_HALT ", 0) == 0) {
            try {
                // Format: SET_SLOT_HALT <bank:0|1> <slot> <mode:-1=inherit|0=det|1=stoch>
                std::istringstream iss(line.substr(14));
                int bank = 1, slot = 0, mode = -1;
                if (!(iss >> bank >> slot >> mode)) {
                    throw std::runtime_error("Malformed SET_SLOT_HALT (expected bank slot mode)");
                }
                if (bank < 0 || bank > 1) throw std::runtime_error("SET_SLOT_HALT bank out of range");
                if (slot < 0 || slot >= InklingEngine::kMaxSlotsCap) {
                    throw std::runtime_error("SET_SLOT_HALT slot out of range");
                }
                const uint8_t enc = (mode > 0) ? 2u : ((mode == 0) ? 1u : 0u);
                if (eng.has_elastic_bank1()) {
                    if (bank == 1) {
                        if (slot >= eng.elastic_b1.max_slots) {
                            throw std::runtime_error("SET_SLOT_HALT bank1 slot out of range");
                        }
                        eng.elastic_b1.slots[slot].stochastic_halt = enc;
                        if (eng.active_kv_bank == 1) eng.slot_stochastic_halt[slot] = enc;
                    } else {
                        if (slot != 0) throw std::runtime_error("SET_SLOT_HALT bank0 requires slot 0");
                        eng.bank0_saved.slot_stochastic_halt0 = enc;
                        if (eng.active_kv_bank == 0) eng.slot_stochastic_halt[0] = enc;
                    }
                } else {
                    if (slot >= eng.num_slots) throw std::runtime_error("SET_SLOT_HALT slot out of range");
                    eng.slot_stochastic_halt[slot] = enc;
                }
                fprintf(stdout, "OK_SLOT_HALT %d %d %d\n", bank, slot, mode);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("ELASTIC_FREE_SLOT ", 0) == 0) {
            try {
                std::istringstream iss(line.substr(18));
                int slot = 0, promote = 0;
                if (!(iss >> slot)) throw std::runtime_error("Malformed ELASTIC_FREE_SLOT");
                iss >> promote;
                size_t pr_b = 0;
                eng.elastic_bank1_free_slot(slot, promote != 0, &pr_b);
                if (eng.has_elastic_bank1()) scratch_slot_cache.reset_slot(slot);
                fprintf(stdout, "OK_ELASTIC_FREE %d %d %d %zu %zu\n",
                        slot, eng.elastic_b1.allocated_slots_count(),
                        eng.elastic_b1.total_ring_tokens(),
                        pr_b, eng.expert_store.total_vram_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "ELASTIC_RECLAIM_ALL") {
            try {
                int freed_slots = 0;
                size_t pr_b = 0;
                eng.elastic_bank1_reclaim_all(&freed_slots, &pr_b);
                if (eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
                fprintf(stdout, "OK_ELASTIC_RECLAIM %d %zu %zu %zu\n",
                        freed_slots, pr_b,
                        eng.expert_store.total_vram_experts,
                        eng.expert_store.total_nvme_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "ELASTIC_STATUS") {
            try {
                fprintf(stdout, "OK_ELASTIC_STATUS %d %d %d %llu %llu %llu %llu %zu ",
                        eng.elastic_b1.allocated_slots_count(),
                        eng.elastic_b1.total_ring_tokens(),
                        eng.elastic_b1.total_context,
                        static_cast<unsigned long long>(eng.elastic_b1.stat_scale_ups),
                        static_cast<unsigned long long>(eng.elastic_b1.stat_scale_downs),
                        static_cast<unsigned long long>(eng.elastic_b1.stat_vram_evicted_bytes),
                        static_cast<unsigned long long>(eng.elastic_b1.stat_vram_promoted_bytes),
                        eng.expert_store.total_vram_experts);
                for (int s = 0; s < eng.elastic_b1.max_slots; ++s) {
                    if (s > 0) fputc(',', stdout);
                    fprintf(stdout, "%d", eng.elastic_b1.slots[s].allocated ? eng.elastic_b1.slots[s].ring : 0);
                }
                if (eng.elastic_b1.max_slots == 0) fputc('-', stdout);
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("SAVE_SLOT_KV ", 0) == 0) {
            try {
                std::istringstream iss(line.substr(13));
                int slot = 0;
                if (!(iss >> slot)) throw std::runtime_error("Malformed SAVE_SLOT_KV");
                std::string path;
                std::getline(iss, path);
                while (!path.empty() && (path.back() == '\r' || path.back() == '\n' || path.back() == ' ' || path.back() == '\t')) path.pop_back();
                size_t p0 = 0;
                while (p0 < path.size() && (path[p0] == ' ' || path[p0] == '\t')) ++p0;
                path = path.substr(p0);
                if (!eng.has_elastic_bank1()) throw std::runtime_error("SAVE_SLOT_KV requires elastic bank1");
                if (slot < 0 || slot >= eng.elastic_b1.max_slots) throw std::runtime_error("SAVE_SLOT_KV slot out of range");
                size_t sb = 0;
                double sms = 0.0;
                const bool ok = eng.save_slot_kv_cache(slot, path, scratch_slot_cache.tokens[slot], &sb, &sms);
                const int saved_pos = ok ? static_cast<int>(scratch_slot_cache.tokens[slot].size()) : 0;
                fprintf(stdout, "OK_SAVE_SLOT_KV %d %d %zu %.2f\n", slot, saved_pos, sb, sms);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("LOAD_SLOT_KV ", 0) == 0) {
            try {
                std::istringstream iss(line.substr(13));
                int slot = 0, min_ring = 0;
                if (!(iss >> slot >> min_ring)) throw std::runtime_error("Malformed LOAD_SLOT_KV");
                std::string path;
                std::getline(iss, path);
                while (!path.empty() && (path.back() == '\r' || path.back() == '\n' || path.back() == ' ' || path.back() == '\t')) path.pop_back();
                size_t p0 = 0;
                while (p0 < path.size() && (path[p0] == ' ' || path[p0] == '\t')) ++p0;
                path = path.substr(p0);
                if (!eng.has_elastic_bank1()) throw std::runtime_error("LOAD_SLOT_KV requires elastic bank1");
                std::vector<int> loaded_toks;
                size_t lb = 0;
                double lms = 0.0;
                std::string err_why;
                bool is_stale = false;
                if (eng.load_slot_kv_cache(slot, path, min_ring, loaded_toks, &lb, &lms, &err_why, &is_stale)) {
                    const int pos = static_cast<int>(loaded_toks.size());
                    scratch_slot_cache.tokens[slot] = std::move(loaded_toks);
                    scratch_slot_cache.img_spans[slot].clear();
                    scratch_slot_cache.touch(slot);
                    fprintf(stdout, "OK_LOAD_SLOT_KV %d %d %d %zu %.2f\n",
                            slot, pos, eng.elastic_b1.slots[slot].ring, lb, lms);
                } else if (is_stale) {
                    fprintf(stdout, "ERR_STALE_KV %s\n", err_why.c_str());
                } else {
                    fprintf(stdout, "ERR %s\n", err_why.empty() ? "LOAD_SLOT_KV failed" : err_why.c_str());
                }
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("IMG_EMBEDS ", 0) == 0) {
            try {
                std::string path = line.substr(11);
                while (!path.empty() && (path.back() == '\r' || path.back() == '\n' || path.back() == ' ' || path.back() == '\t')) {
                    path.pop_back();
                }
                size_t p0 = 0;
                while (p0 < path.size() && (path[p0] == ' ' || path[p0] == '\t')) ++p0;
                path = path.substr(p0);
                load_image_embeds_file(path, InklingEngine::H, staged_img_spans);
                size_t tot_toks = 0;
                for (const auto& sp : staged_img_spans) tot_toks += sp.meta.num_tokens;
                fprintf(stdout, "IMG_OK %zu %zu\n", staged_img_spans.size(), tot_toks);
                fflush(stdout);
            } catch (const std::exception& e) {
                staged_img_spans.clear();
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("SET_MTP_DRAFT_TEMP_SCALE ", 0) == 0) {
            try {
                float sc = std::stof(line.substr(25));
                if (sc < 0.0f) sc = 0.0f;
                eng.cfg.mtp_draft_temp_scale = sc;
                fprintf(stderr, "[inkd-worker] Updated mtp_draft_temp_scale=%.3f\n", sc);
                fprintf(stdout, "OK %.3f\n", sc);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("SET_STEER ", 0) == 0) {
            try {
                float sc = 0.0f;
                int l0 = 12, l1 = 47, mode = 0;
                int n = sscanf(line.c_str() + 10, "%f %d %d %d", &sc, &l0, &l1, &mode);
                if (n < 1) throw std::runtime_error("usage: SET_STEER <scale> [l0] [l1] [mode]");
                if (n < 2) l0 = eng.cfg.steer_l0;
                if (n < 3) l1 = eng.cfg.steer_l1;
                if (n < 4) mode = eng.cfg.steer_mode;
                eng.set_steer(sc, l0, l1, mode);
                bank_sessions[0].reset();
                bank_sessions[1].reset();
                eng.reset_all_banks();
                slot_cache.reset_all();
                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
                fprintf(stderr, "[inkd-worker] Updated steer: scale=%.3f layers=%d..%d mode=%d loaded=%d (KV prefix caches reset)\n",
                        sc, l0, l1, mode, int(eng.steer_loaded));
                fprintf(stdout, "OK %.3f %d %d %d\n", sc, l0, l1, mode);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "SHRINK_KV" || line == "SHRINK_KV FORCE") {
            try {
                const bool force_all = (line == "SHRINK_KV FORCE");
                staged_img_spans.clear();
                eng.clear_pending_img_spans();
                bool shrunk = false;
                if (force_all) {
                    bank_sessions[0].reset();
                    bank_sessions[1].reset();
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(0);
                    if (eng.has_elastic_bank1()) eng.elastic_bank1_reclaim_all();
                    const bool had_shadow_slabs = eng.shadow_kv_active && (eng.shadow_kv.total_host_slab_bytes() > 0);
                    eng.reset_all_banks();
                    shrunk = eng.maybe_shrink_kv_to_init() || had_shadow_slabs;
                    slot_cache.reset_all();
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
                    last_saved_bank0_pos = 0;
                    max_disk_bank0_pos = 0;
                    bank0_kv_save_pending = false;
                    fprintf(stderr, "[inkd-worker] SHRINK_KV FORCE reset all banks (ring=%d)\n", eng.global_ring);
                } else if (eng.has_elastic_bank1()) {
                    int freed_s = 0;
                    size_t prom_b = 0;
                    eng.elastic_bank1_reclaim_all(&freed_s, &prom_b);
                    scratch_slot_cache.reset_all();
                    shrunk = (freed_s > 0) || (prom_b > 0);
                } else if (eng.has_scratch_bank()) {
                    // Protect Bank 0's long main-session KV cache! Only clear Bank-1 scratch on /conversations/end,
                    // and never disturb an active concurrent Bank-1 compaction session.
                    if (bank_sessions[1].active) {
                        shrunk = false;
                        fprintf(stderr, "[inkd-worker] SHRINK_KV skipped: Bank-1 session currently active (b0_pos=%d)\n",
                                eng.bank_slot_pos0(0));
                    } else {
                        const int prev_bank = eng.active_kv_bank;
                        const int b0_pos = eng.bank_slot_pos0(0);
                        const int b1_pos = eng.bank_slot_pos0(1);
                        eng.switch_kv_bank(1);
                        const size_t freed_b1_ram = eng.shadow_kv_active ? eng.shadow_kv.total_host_slab_bytes() : 0ull;
                        bool had_b1_ckpt = false;
                        for (int ci = 0; ci < InklingEngine::kPromptCkptCap; ++ci) {
                            if (eng.prompt_ckpts[ci].h_swa_kv != nullptr) { had_b1_ckpt = true; break; }
                        }
                        const bool had_b1_state = (b1_pos > 0) || (freed_b1_ram > 0) || had_b1_ckpt;
                        eng.reset_state();
                        eng.free_prompt_checkpoints();
                        scratch_slot_cache.reset_all();
                        eng.switch_kv_bank(prev_bank);
                        if (!(bank_sessions[0].active && bank_sessions[0].phase == BankSession::Phase::PREFILLING)) {
                            eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                        }
                        shrunk = had_b1_state;
                        fprintf(stderr,
                                "[inkd-worker] SHRINK_KV cleared Bank-1 scratch only (b1_pos=%d->0, freed=%.1f MiB%s, b0_pos=%d preserved)\n",
                                b1_pos, freed_b1_ram / double(1ull << 20), had_b1_ckpt ? "+ckpts" : "", b0_pos);
                    }
                } else if (eng.global_ring > eng.kv_init_ring) {
                    eng.reset_all_banks();
                    shrunk = eng.maybe_shrink_kv_to_init();
                    slot_cache.reset_all();
                    last_saved_bank0_pos = 0;
                    fprintf(stderr, "[inkd-worker] SHRINK_KV shrank single-bank dynamic ring to %d\n", eng.global_ring);
                } else {
                    fprintf(stderr,
                            "[inkd-worker] SHRINK_KV preserved Bank-0 cache (b0_pos=%d, ring=%d; pass SHRINK_KV FORCE to wipe)\n",
                            eng.bank_slot_pos0(0), eng.global_ring);
                }
                fprintf(stdout, "OK_SHRINK %d %d %zu\n",
                        shrunk ? 1 : 0, eng.global_ring, eng.expert_store.total_vram_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("EVICT_VRAM ", 0) == 0) {
            try {
                const size_t target_free = static_cast<size_t>(std::stoull(line.substr(11)));
                size_t free_after = 0;
                const size_t freed = eng.evict_vram_for_external(target_free, &free_after);
                fprintf(stdout, "OK_EVICT %zu %zu %zu %zu\n",
                        freed, free_after,
                        eng.expert_store.total_vram_experts,
                        eng.expert_store.total_nvme_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "RECLAIM_VRAM") {
            try {
                size_t free_after = 0;
                const size_t reclaimed = eng.reclaim_vram_from_external(&free_after);
                fprintf(stdout, "OK_RECLAIM %zu %zu %zu %zu\n",
                        reclaimed, free_after,
                        eng.expert_store.total_vram_experts,
                        eng.expert_store.total_nvme_experts);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line == "RELOAD_ADAPTER" || line.rfind("RELOAD_ADAPTER ", 0) == 0) {
            try {
                std::string path = (line.size() > 15) ? line.substr(15) : "";
                while (!path.empty() && (path.back() == '\r' || path.back() == '\n' || path.back() == ' ' || path.back() == '\t')) {
                    path.pop_back();
                }
                size_t p0 = 0;
                while (p0 < path.size() && (path[p0] == ' ' || path[p0] == '\t')) ++p0;
                path = path.substr(p0);
                auto t0 = std::chrono::steady_clock::now();
                bank_sessions[0].reset();
                bank_sessions[1].reset();
                staged_img_spans.clear();
                eng.clear_pending_img_spans();
                eng.reload_adapter(path);
                if (eng.has_elastic_bank1()) eng.elastic_bank1_reclaim_all();
                eng.reset_all_banks();
                slot_cache.reset_all();
                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
                last_saved_bank0_pos = 0;
                max_disk_bank0_pos = 0;
                bank0_kv_save_pending = false;
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stdout, "OK RELOADED %d %.2f %s\n",
                        eng.lora.active ? eng.lora.rank : 0, ms, path.empty() ? "stock" : path.c_str());
                fflush(stdout);
            } catch (const std::exception& e) {
                eng.reset_all_banks();
                slot_cache.reset_all();
                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) scratch_slot_cache.reset_all();
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("FREE_SLOT ", 0) == 0) {
            try {
                int slot = std::stoi(line.substr(10));
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                eng.reset_slot(slot);
                sc.reset_slot(slot);
                fprintf(stdout, "OK\n");
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("PREFILL_SLOT ", 0) == 0) {
            try {
                // Format: PREFILL_SLOT <slot> <append:0|1> <temp> <top_p> <seed> <csv_ids>
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                std::istringstream iss(line.substr(13));
                int slot = 0;
                int append = 0;
                float temp = 0.0f;
                float top_p = 1.0f;
                uint64_t seed = 42;
                std::string csv_ids;
                if (!(iss >> slot >> append >> temp >> top_p >> seed)) {
                    throw std::runtime_error("Malformed PREFILL_SLOT arguments");
                }
                std::getline(iss, csv_ids);
                std::vector<int> tokens = parse_csv_ids(csv_ids);
                if (tokens.empty()) throw std::runtime_error("empty tokens in PREFILL_SLOT");
                if (slot < 0 || slot >= eng.num_slots) throw std::runtime_error("slot out of range");
                const int base_pos = append ? eng.slot_pos[slot] : 0;
                const int needed_pos = base_pos + static_cast<int>(tokens.size()) + 2;
                if (needed_pos >= 1048576) {
                    throw std::runtime_error("PREFILL_SLOT exceeds hard architectural max_context (1048576)");
                }
                if (!eng.elastic_bank1_active) {
                    if (!append && eng.num_slots == 1 && eng.global_ring > eng.kv_init_ring &&
                        static_cast<int>(tokens.size()) + 4096 < eng.kv_init_ring) {
                        eng.maybe_shrink_kv_to_init();
                        sc.reset_all();
                    }
                    eng.ensure_kv_capacity(needed_pos);
                } else {
                    eng.ensure_elastic_slot_capacity(slot, needed_pos);
                }
                auto t0 = std::chrono::steady_clock::now();
                float lp = 0.0f;
                int first_tok = eng.prefill_slot(slot, tokens, append != 0, temp, top_p, seed, &lp);
                sc.on_prefill_slot(slot, append != 0, tokens, eng.slot_pos[slot]);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (eng.loop_b5.active) {
                    fprintf(stdout, "OK_PREFILL %d %d %d %.6f %.2f %.6f %u\n",
                            slot, eng.slot_pos[slot], first_tok, lp, ms,
                            eng.slot_last_p_loop[slot],
                            static_cast<unsigned>(eng.slot_last_loop_action[slot]));
                } else {
                    fprintf(stdout, "OK_PREFILL %d %d %d %.6f %.2f\n", slot, eng.slot_pos[slot], first_tok, lp, ms);
                }
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("PREFILL_MULTI ", 0) == 0) {
            try {
                // Format: PREFILL_MULTI <slot0>:<append0>:<temp0>:<top_p0>:<seed0>:<csv_ids0> [<slot1>:... ...]
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                std::istringstream iss(line.substr(14));
                std::string item;
                std::vector<int> slots;
                std::vector<bool> appends;
                std::vector<float> temps, top_ps;
                std::vector<uint64_t> seeds;
                std::vector<std::vector<int>> token_lists;
                size_t total_delta = 0;
                size_t total_cached = 0;
                while (iss >> item) {
                    std::vector<std::string> fields;
                    std::stringstream ss(item);
                    std::string f;
                    while (std::getline(ss, f, ':')) fields.push_back(f);
                    if (fields.size() != 6) {
                        throw std::runtime_error("Malformed PREFILL_MULTI item (expected slot:append:temp:top_p:seed:csv_ids)");
                    }
                    int sl = std::stoi(fields[0]);
                    int ap = std::stoi(fields[1]);
                    float tp = std::stof(fields[2]);
                    float pp = std::stof(fields[3]);
                    uint64_t sd = std::stoull(fields[4]);
                    std::vector<int> toks = parse_csv_ids(fields[5]);
                    if (toks.empty()) throw std::runtime_error("empty tokens in PREFILL_MULTI");
                    if (sl < 0 || sl >= eng.num_slots) throw std::runtime_error("PREFILL_MULTI slot out of range");
                    const int base_pos = ap ? eng.slot_pos[sl] : 0;
                    if (base_pos + static_cast<int>(toks.size()) + 2 >= 1048576) {
                        throw std::runtime_error("PREFILL_MULTI exceeds hard architectural max_context (1048576)");
                    }
                    if (eng.elastic_bank1_active) {
                        eng.ensure_elastic_slot_capacity(sl, base_pos + static_cast<int>(toks.size()) + 2);
                    } else {
                        eng.ensure_kv_capacity(base_pos + static_cast<int>(toks.size()) + 2);
                    }
                    slots.push_back(sl);
                    appends.push_back(ap != 0);
                    temps.push_back(tp);
                    top_ps.push_back(pp);
                    seeds.push_back(sd);
                    total_cached += static_cast<size_t>(base_pos);
                    total_delta += toks.size();
                    token_lists.push_back(std::move(toks));
                }
                if (slots.empty()) throw std::runtime_error("PREFILL_MULTI requires at least 1 item");
                auto t0 = std::chrono::steady_clock::now();
                std::vector<int> first_toks;
                std::vector<float> lps;
                eng.prefill_slots_batched(slots, token_lists, appends, temps, top_ps, seeds, first_toks, lps);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = 0; i < slots.size(); ++i) {
                    sc.on_prefill_slot(slots[i], appends[i], token_lists[i], eng.slot_pos[slots[i]]);
                }
                fprintf(stdout, "OK_PREFILL_MULTI %.2f", ms);
                for (size_t i = 0; i < slots.size(); ++i) {
                    if (eng.loop_b5.active) {
                        fprintf(stdout, " %d:%d:%d:%.6f:%.6f:%u",
                                slots[i], eng.slot_pos[slots[i]], first_toks[i], lps[i],
                                eng.slot_last_p_loop[slots[i]],
                                static_cast<unsigned>(eng.slot_last_loop_action[slots[i]]));
                    } else {
                        fprintf(stdout, " %d:%d:%d:%.6f", slots[i], eng.slot_pos[slots[i]], first_toks[i], lps[i]);
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
                fprintf(stderr,
                        "[inkd-worker] PREFILL_MULTI: K=%zu cached_tok=%zu delta_tok=%zu in %.2fms (%.1f delta_tok/s)\n",
                        slots.size(), total_cached, total_delta, ms,
                        static_cast<double>(total_delta) / std::max(ms / 1000.0, 1e-6));
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("FORK_SLOT ", 0) == 0) {
            try {
                // Format: FORK_SLOT <src_slot> <dst_slot_csv>
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                std::istringstream iss(line.substr(10));
                int src_slot = 0;
                std::string dst_csv;
                if (!(iss >> src_slot)) throw std::runtime_error("Malformed FORK_SLOT src_slot");
                std::getline(iss, dst_csv);
                std::vector<int> dst_slots = parse_csv_ids(dst_csv);
                if (dst_slots.empty()) throw std::runtime_error("FORK_SLOT requires at least one dst_slot");
                auto t0 = std::chrono::steady_clock::now();
                for (int dst : dst_slots) {
                    eng.fork_slot(src_slot, dst);
                    sc.on_fork_slot(src_slot, dst, eng.slot_pos[src_slot], eng.slot_pos[dst]);
                }
                INKD_CUDA_CHECK(cudaStreamSynchronize(eng.compute_stream));
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stdout, "OK_FORK %d %d %.3f\n", src_slot, eng.slot_pos[src_slot], ms);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("PREFILL_FORK ", 0) == 0) {
            try {
                // Format: PREFILL_FORK <src_slot>:<csv_ids> <slot0>:<temp0>:<top_p0>:<seed0> [...]
                // Prefills src_slot ONCE, samples all target slots via sample_last_logits_broadcast, and FORK_SLOTs src -> dsts!
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                std::istringstream iss(line.substr(13));
                std::string head;
                if (!(iss >> head)) throw std::runtime_error("Malformed PREFILL_FORK header");
                const size_t colon = head.find(':');
                if (colon == std::string::npos) {
                    throw std::runtime_error("Malformed PREFILL_FORK header (expected src_slot:csv_ids)");
                }
                const int src_slot = std::stoi(head.substr(0, colon));
                const std::vector<int> toks = parse_csv_ids(head.substr(colon + 1));
                if (toks.empty()) throw std::runtime_error("PREFILL_FORK empty tokens");
                if (src_slot < 0 || src_slot >= eng.num_slots) {
                    throw std::runtime_error("PREFILL_FORK src_slot out of range");
                }
                if (static_cast<int>(toks.size()) + 2 >= 1048576) {
                    throw std::runtime_error("PREFILL_FORK exceeds hard architectural max_context (1048576)");
                }
                std::vector<int> slots;
                std::vector<float> temps, top_ps;
                std::vector<uint64_t> seeds;
                bool seen[InklingEngine::kMaxSlotsCap] = {};
                std::string item;
                while (iss >> item) {
                    std::vector<std::string> fields;
                    std::stringstream ss(item);
                    std::string f;
                    while (std::getline(ss, f, ':')) fields.push_back(f);
                    if (fields.size() != 4) {
                        throw std::runtime_error("Malformed PREFILL_FORK target (expected slot:temp:top_p:seed)");
                    }
                    const int sl = std::stoi(fields[0]);
                    if (sl < 0 || sl >= eng.num_slots) throw std::runtime_error("PREFILL_FORK target slot out of range");
                    if (seen[sl]) throw std::runtime_error("PREFILL_FORK duplicate target slot");
                    seen[sl] = true;
                    slots.push_back(sl);
                    temps.push_back(std::stof(fields[1]));
                    top_ps.push_back(std::stof(fields[2]));
                    seeds.push_back(std::stoull(fields[3]));
                }
                if (slots.empty()) throw std::runtime_error("PREFILL_FORK requires at least 1 target slot");
                if (!seen[src_slot]) throw std::runtime_error("PREFILL_FORK src_slot must appear in target slots");

                std::vector<int> first_toks;
                std::vector<float> first_lps;
                double pf_ms = 0.0;
                double fork_ms = 0.0;
                bool any_slot_stoch = false;
                for (int sl : slots) {
                    if (eng.slot_is_stochastic(sl)) { any_slot_stoch = true; break; }
                }
                const bool can_broadcast =
                    !eng.loop_b5.active ||
                    !any_slot_stoch ||
                    (eng.cfg.loop_b5_prefill_t2 && toks.size() > static_cast<size_t>(InklingEngine::MTP_BLOCK));
                if (!can_broadcast) {
                    auto t0 = std::chrono::steady_clock::now();
                    std::vector<std::vector<int>> tlists(slots.size(), toks);
                    std::vector<bool> apps(slots.size(), false);
                    eng.prefill_slots_batched(slots, tlists, apps, temps, top_ps, seeds, first_toks, first_lps);
                    pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    for (size_t i = 0; i < slots.size(); ++i) {
                        sc.on_prefill_slot(slots[i], false, toks, eng.slot_pos[slots[i]]);
                    }
                } else {
                    auto t0 = std::chrono::steady_clock::now();
                    if (eng.elastic_bank1_active) {
                        eng.ensure_elastic_slot_capacity(src_slot, static_cast<int>(toks.size()) + 2);
                    } else {
                        eng.ensure_kv_capacity(static_cast<int>(toks.size()) + 2);
                    }
                    eng.prefill_slot(src_slot, toks, /*append=*/false, temps[0], top_ps[0], seeds[0], nullptr);
                    const uint32_t pos_last = static_cast<uint32_t>(eng.slot_pos[src_slot] - 1);
                    eng.sample_last_logits_broadcast(
                        static_cast<int>(slots.size()), temps, top_ps, seeds, pos_last, first_toks, first_lps);
                    auto t1 = std::chrono::steady_clock::now();
                    pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    sc.on_prefill_slot(src_slot, false, toks, eng.slot_pos[src_slot]);
                    for (int sl : slots) {
                        if (sl == src_slot) continue;
                        eng.fork_slot(src_slot, sl);
                        sc.on_fork_slot(src_slot, sl, eng.slot_pos[src_slot], eng.slot_pos[sl]);
                    }
                    INKD_CUDA_CHECK(cudaStreamSynchronize(eng.compute_stream));
                    fork_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                }
                fprintf(stdout, "OK_PREFILL_FORK %.2f %.3f", pf_ms, fork_ms);
                for (size_t i = 0; i < slots.size(); ++i) {
                    const int sl = slots[i];
                    if (eng.loop_b5.active) {
                        fprintf(stdout, " %d:%d:%d:%.6f:%.6f:%u",
                                sl, eng.slot_pos[sl], first_toks[i], first_lps[i],
                                eng.slot_last_p_loop[sl],
                                static_cast<unsigned>(eng.slot_last_loop_action[sl]));
                    } else {
                        fprintf(stdout, " %d:%d:%d:%.6f", sl, eng.slot_pos[sl], first_toks[i], first_lps[i]);
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("STEP_MIXED ", 0) == 0) {
            try {
                // Format: STEP_MIXED <slot>:<mode>:<temp>:<top_p>:<seed>:<csv_ids> [...]
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                // Modes:
                //   D = 1-tok decode (append=1, is_decode=1, sample_last=1)
                //   P = fresh prefill final chunk (append=0, is_decode=0, sample_last=1)
                //   p = fresh prefill intermediate chunk (append=0, is_decode=0, sample_last=0)
                //   A = append prefill final chunk (append=1, is_decode=0, sample_last=1)
                //   a = append prefill intermediate chunk (append=1, is_decode=0, sample_last=0)
                std::istringstream iss(line.substr(11));
                std::string item;
                std::vector<MixedSegment> segs;
                while (iss >> item) {
                    std::vector<std::string> fields;
                    std::stringstream ss(item);
                    std::string f;
                    while (std::getline(ss, f, ':')) fields.push_back(f);
                    if (fields.size() != 6) {
                        throw std::runtime_error("Malformed STEP_MIXED item (expected slot:mode:temp:top_p:seed:csv_ids)");
                    }
                    MixedSegment ms{};
                    ms.slot_id = std::stoi(fields[0]);
                    if (ms.slot_id < 0 || ms.slot_id >= eng.num_slots) {
                        throw std::runtime_error("STEP_MIXED slot out of range");
                    }
                    if (fields[1].size() != 1) throw std::runtime_error("Malformed STEP_MIXED mode: " + fields[1]);
                    const char m = fields[1][0];
                    if (m == 'D') {
                        ms.append = true; ms.is_decode = true; ms.sample_last = true;
                    } else if (m == 'P') {
                        ms.append = false; ms.is_decode = false; ms.sample_last = true;
                    } else if (m == 'p') {
                        ms.append = false; ms.is_decode = false; ms.sample_last = false;
                    } else if (m == 'A') {
                        ms.append = true; ms.is_decode = false; ms.sample_last = true;
                    } else if (m == 'a') {
                        ms.append = true; ms.is_decode = false; ms.sample_last = false;
                    } else {
                        throw std::runtime_error("Unknown STEP_MIXED mode: " + fields[1]);
                    }
                    ms.temp = std::stof(fields[2]);
                    ms.top_p = std::stof(fields[3]);
                    ms.seed = std::stoull(fields[4]);
                    ms.tokens = parse_csv_ids(fields[5]);
                    if (ms.tokens.empty()) throw std::runtime_error("STEP_MIXED empty tokens");
                    if (ms.is_decode && ms.tokens.size() != 1) {
                        throw std::runtime_error("STEP_MIXED decode segment must have exactly 1 token");
                    }
                    const int base_pos = ms.append ? eng.slot_pos[ms.slot_id] : 0;
                    const int margin = ms.is_decode ? 1 : 2;
                    if (base_pos + static_cast<int>(ms.tokens.size()) + margin > eng.max_context_limit) {
                        throw std::runtime_error("STEP_MIXED exceeds max_context");
                    }
                    segs.push_back(std::move(ms));
                }
                if (segs.empty()) throw std::runtime_error("STEP_MIXED requires at least 1 segment");
                auto t0 = std::chrono::steady_clock::now();
                std::vector<MixedStepResult> res;
                eng.step_mixed(segs, res);
                double ms_el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = 0; i < segs.size(); ++i) {
                    const int sl = segs[i].slot_id;
                    if (segs[i].is_decode) {
                        sc.on_step_slot(sl, segs[i].tokens[0], eng.slot_pos[sl]);
                    } else {
                        sc.on_prefill_slot(sl, segs[i].append, segs[i].tokens, eng.slot_pos[sl]);
                    }
                }
                fprintf(stdout, "OK_MIXED %.2f", ms_el);
                for (size_t i = 0; i < res.size(); ++i) {
                    const auto& r = res[i];
                    if (eng.loop_b5.active) {
                        fprintf(stdout, " %d:%d:%d:%d:%.6f:%.6f:%u",
                                r.slot_id, r.pos, r.sampled ? 1 : 0, r.next_token, r.logprob,
                                r.p_loop, static_cast<unsigned>(r.loop_action));
                    } else {
                        fprintf(stdout, " %d:%d:%d:%d:%.6f",
                                r.slot_id, r.pos, r.sampled ? 1 : 0, r.next_token, r.logprob);
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("STEP_BATCH_SPEC ", 0) == 0 || line.rfind("STEP_BATCH_N ", 0) == 0) {
            try {
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                const bool is_multi_n = (line.rfind("STEP_BATCH_N ", 0) == 0);
                std::istringstream iss(line.substr(is_multi_n ? 13 : 16));
                int max_steps = 1;
                if (is_multi_n) {
                    if (!(iss >> max_steps)) throw std::runtime_error("Malformed STEP_BATCH_N max_steps");
                    max_steps = std::max(1, std::min(32, max_steps));
                }
                int eos_id = -1;
                if (!(iss >> eos_id)) throw std::runtime_error("Malformed STEP_BATCH_SPEC/N eos_id");
                std::string item;
                std::vector<BatchSpecSlotInput> reqs;
                while (iss >> item) {
                    std::vector<std::string> fields;
                    std::stringstream ss(item);
                    std::string f;
                    while (std::getline(ss, f, ':')) fields.push_back(f);
                    if (fields.size() < 2) throw std::runtime_error("Malformed STEP_BATCH_SPEC/N item: " + item);
                    BatchSpecSlotInput r{};
                    r.slot_id = std::stoi(fields[0]);
                    r.token_id = std::stoi(fields[1]);
                    r.temp = (fields.size() >= 3 && !fields[2].empty()) ? std::stof(fields[2]) : 0.0f;
                    r.top_p = (fields.size() >= 4 && !fields[3].empty()) ? std::stof(fields[3]) : 1.0f;
                    r.seed = (fields.size() >= 5 && !fields[4].empty()) ? std::stoull(fields[4]) : 42ull;
                    r.max_emit = (fields.size() >= 6 && !fields[5].empty()) ? std::stoi(fields[5]) : 1000000;
                    if (r.slot_id < 0 || r.slot_id >= eng.num_slots) {
                        throw std::runtime_error("STEP_BATCH_SPEC/N slot out of range");
                    }
                    reqs.push_back(r);
                }
                if (reqs.empty()) throw std::runtime_error("STEP_BATCH_SPEC/N requires at least 1 slot");

                const size_t B = reqs.size();
                std::vector<BatchSpecSlotOutput> acc(B);
                for (size_t i = 0; i < B; ++i) acc[i].slot_id = reqs[i].slot_id;
                const bool use_spec = (!is_multi_n) || ((eng.num_slots > 1 || eng.elastic_bank1_active) && eng.cfg.batch_suffix_draft);

                for (int st_i = 0; st_i < max_steps; ++st_i) {
                    bool stop_after = false;
                    if (use_spec) {
                        std::vector<BatchSpecSlotOutput> step_out;
                        eng.decode_step_batch_spec(reqs, eos_id, step_out);
                        for (size_t i = 0; i < B; ++i) {
                            const int sl = reqs[i].slot_id;
                            const auto& so = step_out[i];
                            sc.on_prefill_slot(sl, /*append=*/true, so.committed_tokens, eng.slot_pos[sl]);
                            acc[i].tokens.insert(acc[i].tokens.end(), so.tokens.begin(), so.tokens.end());
                            acc[i].logprobs.insert(acc[i].logprobs.end(), so.logprobs.begin(), so.logprobs.end());
                            if (eng.loop_b5.active) {
                                acc[i].p_loops.insert(acc[i].p_loops.end(), so.p_loops.begin(), so.p_loops.end());
                                acc[i].loop_actions.insert(acc[i].loop_actions.end(), so.loop_actions.begin(), so.loop_actions.end());
                            }
                            const int last_tok = so.tokens.empty() ? -1 : so.tokens.back();
                            reqs[i].token_id = last_tok;
                            reqs[i].max_emit -= static_cast<int>(so.tokens.size());
                            if ((eos_id >= 0 && last_tok == eos_id) ||
                                reqs[i].max_emit <= 0 ||
                                eng.slot_pos[sl] + 2 >= 1048576) {
                                stop_after = true;
                            }
                        }
                    } else {
                        std::vector<int> slots(B), toks(B), next_toks;
                        std::vector<float> temps(B), top_ps(B), lps;
                        std::vector<uint64_t> seeds(B);
                        for (size_t i = 0; i < B; ++i) {
                            slots[i] = reqs[i].slot_id;
                            toks[i] = reqs[i].token_id;
                            temps[i] = reqs[i].temp;
                            top_ps[i] = reqs[i].top_p;
                            seeds[i] = reqs[i].seed;
                        }
                        eng.decode_step_batch(slots, toks, temps, top_ps, seeds, next_toks, lps);
                        for (size_t i = 0; i < B; ++i) {
                            const int sl = slots[i];
                            sc.on_step_slot(sl, toks[i], eng.slot_pos[sl]);
                            acc[i].tokens.push_back(next_toks[i]);
                            acc[i].logprobs.push_back(lps[i]);
                            if (eng.loop_b5.active) {
                                acc[i].p_loops.push_back(eng.slot_last_p_loop[sl]);
                                acc[i].loop_actions.push_back(eng.slot_last_loop_action[sl]);
                            }
                            reqs[i].token_id = next_toks[i];
                            reqs[i].max_emit -= 1;
                            if ((eos_id >= 0 && next_toks[i] == eos_id) ||
                                reqs[i].max_emit <= 0 ||
                                eng.slot_pos[sl] + 2 >= 1048576) {
                                stop_after = true;
                            }
                        }
                    }
                    if (stop_after) break;
                }

                fprintf(stdout, "TOK_BATCH_SPEC");
                for (size_t i = 0; i < B; ++i) {
                    const auto& ob = acc[i];
                    fprintf(stdout, " %d:%zu:", ob.slot_id, ob.tokens.size());
                    for (size_t k = 0; k < ob.tokens.size(); ++k) {
                        if (k > 0) fputc(',', stdout);
                        fprintf(stdout, "%d", ob.tokens[k]);
                    }
                    fputc(':', stdout);
                    for (size_t k = 0; k < ob.logprobs.size(); ++k) {
                        if (k > 0) fputc(',', stdout);
                        fprintf(stdout, "%.6f", ob.logprobs[k]);
                    }
                    if (eng.loop_b5.active) {
                        fputc(':', stdout);
                        for (size_t k = 0; k < ob.p_loops.size(); ++k) {
                            if (k > 0) fputc(',', stdout);
                            fprintf(stdout, "%.6f", ob.p_loops[k]);
                        }
                        fputc(':', stdout);
                        for (size_t k = 0; k < ob.loop_actions.size(); ++k) {
                            if (k > 0) fputc(',', stdout);
                            fprintf(stdout, "%u", static_cast<unsigned>(ob.loop_actions[k]));
                        }
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("STEP_BATCH ", 0) == 0) {
            try {
                // Format: STEP_BATCH <slot0>:<tok0>:<temp0>:<top_p0>:<seed0> [<slot1>:... ...]
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(1);
                SlotPrefixCache& sc = eng.has_elastic_bank1() ? scratch_slot_cache : slot_cache;
                std::istringstream iss(line.substr(11));
                std::string item;
                std::vector<int> slots, toks;
                std::vector<float> temps, top_ps;
                std::vector<uint64_t> seeds;
                while (iss >> item) {
                    std::vector<std::string> fields;
                    std::stringstream ss(item);
                    std::string f;
                    while (std::getline(ss, f, ':')) fields.push_back(f);
                    if (fields.size() < 2) throw std::runtime_error("Malformed STEP_BATCH item: " + item);
                    int sl = std::stoi(fields[0]);
                    int tk = std::stoi(fields[1]);
                    float tp = (fields.size() >= 3 && !fields[2].empty()) ? std::stof(fields[2]) : 0.0f;
                    float pp = (fields.size() >= 4 && !fields[3].empty()) ? std::stof(fields[3]) : 1.0f;
                    uint64_t sd = (fields.size() >= 5 && !fields[4].empty()) ? std::stoull(fields[4]) : 42ull;
                    slots.push_back(sl);
                    toks.push_back(tk);
                    temps.push_back(tp);
                    top_ps.push_back(pp);
                    seeds.push_back(sd);
                }
                if (slots.empty()) throw std::runtime_error("STEP_BATCH requires at least 1 slot");
                int max_need = 0;
                for (int sl : slots) {
                    if (sl >= 0 && sl < eng.num_slots) {
                        if (eng.elastic_bank1_active) {
                            eng.ensure_elastic_slot_capacity(sl, eng.slot_pos[sl] + 2);
                        }
                        max_need = std::max(max_need, eng.slot_pos[sl] + 1);
                    }
                }
                if (!eng.elastic_bank1_active) {
                    eng.ensure_kv_capacity(max_need);
                }
                std::vector<int> next_toks;
                std::vector<float> lps;
                eng.decode_step_batch(slots, toks, temps, top_ps, seeds, next_toks, lps);
                for (size_t i = 0; i < slots.size(); ++i) {
                    sc.on_step_slot(slots[i], toks[i], eng.slot_pos[slots[i]]);
                }
                fprintf(stdout, "TOK_BATCH");
                for (size_t i = 0; i < slots.size(); ++i) {
                    if (eng.loop_b5.active) {
                        fprintf(stdout, " %d:%d:%.6f:%.6f:%u",
                                slots[i], next_toks[i], lps[i],
                                eng.slot_last_p_loop[slots[i]],
                                static_cast<unsigned>(eng.slot_last_loop_action[slots[i]]));
                    } else {
                        fprintf(stdout, " %d:%d:%.6f", slots[i], next_toks[i], lps[i]);
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("GEN_BATCH ", 0) == 0) {
            try {
                // Format: GEN_BATCH <G> <max_tokens> <eos_id> <temp> <top_p> <seed0,seed1,...> <csv_prompt_ids>
                std::istringstream iss(line.substr(10));
                int G = 1;
                int max_tokens = 2048;
                int eos_id = 200006;
                float temp = 0.7f;
                float top_p = 0.95f;
                std::string seeds_str, csv_ids;
                if (!(iss >> G >> max_tokens >> eos_id >> temp >> top_p >> seeds_str)) {
                    throw std::runtime_error("Malformed GEN_BATCH arguments");
                }
                std::getline(iss, csv_ids);
                std::vector<int> prompt = parse_csv_ids(csv_ids);
                if (G <= 0 || G > eng.num_slots) {
                    throw std::runtime_error("GEN_BATCH G=" + std::to_string(G) + " exceeds num_slots=" + std::to_string(eng.num_slots));
                }
                if (max_tokens <= 0) throw std::runtime_error("GEN_BATCH max_tokens must be >= 1");
                if (prompt.empty()) throw std::runtime_error("GEN_BATCH empty prompt");
                if (static_cast<int>(prompt.size()) + 4 >= 1048576) {
                    throw std::runtime_error("GEN_BATCH prompt exceeds hard architectural max_context (1048576)");
                }

                std::vector<uint64_t> seeds = parse_csv_u64(seeds_str);
                uint64_t base_seed = seeds.empty() ? 42ull : seeds[0];
                while (static_cast<int>(seeds.size()) < G) {
                    seeds.push_back(base_seed + static_cast<uint64_t>(seeds.size()));
                }
                seeds.resize(G);

                std::vector<PendingImageSpan> req_img_spans;
                req_img_spans.swap(staged_img_spans);
                for (const auto& sp : req_img_spans) {
                    const uint64_t end_p = static_cast<uint64_t>(sp.meta.start_pos) + static_cast<uint64_t>(sp.meta.num_tokens);
                    if (end_p > prompt.size()) {
                        throw std::runtime_error("GEN_BATCH image span exceeds prompt length");
                    }
                }
                const std::vector<ImageSpanMeta> req_img_metas = extract_image_span_metas(req_img_spans);

                // 1. Multi-slot exact strict prefix KV cache lookup across ALL slots!
                SlotPrefixMatch pm = slot_cache.find_best_prefix_slot(prompt, eng.slot_pos, false, &req_img_metas);
                size_t cached_tok = 0;
                size_t delta_tok = prompt.size();
                std::vector<int> phys_slots;
                phys_slots.reserve(static_cast<size_t>(G));
                if (pm.slot >= 0) {
                    cached_tok = pm.matched_len;
                    delta_tok = prompt.size() - cached_tok;
                    phys_slots.push_back(pm.slot);
                    if (G > 1) {
                        auto others = slot_cache.choose_victim_slots(G - 1, pm.slot);
                        phys_slots.insert(phys_slots.end(), others.begin(), others.end());
                    }
                } else {
                    phys_slots = slot_cache.choose_victim_slots(G, -1);
                }
                const int src_slot = phys_slots[0];

                auto t_pf0 = std::chrono::steady_clock::now();
                float lp0 = 0.0f;
                int first0 = 0;
                {
                    struct PendingImgGuard {
                        InklingEngine& e;
                        ~PendingImgGuard() { e.clear_pending_img_spans(); }
                    } img_guard{eng};
                    if (!req_img_spans.empty()) {
                        eng.set_pending_img_spans(std::move(req_img_spans), src_slot);
                    }
                    if (cached_tok > 0) {
                        eng.ensure_kv_capacity(static_cast<int>(prompt.size()) + 4);
                        std::vector<int> delta(prompt.begin() + cached_tok, prompt.end());
                        first0 = eng.prefill_slot(src_slot, delta, /*append=*/true, temp, top_p, seeds[0], &lp0);
                        slot_cache.on_prefill_slot(src_slot, /*append=*/true, delta, eng.slot_pos[src_slot], &req_img_metas);
                    } else {
                        if (eng.num_slots == 1 && eng.global_ring > eng.kv_init_ring &&
                            static_cast<int>(prompt.size()) + 4096 < eng.kv_init_ring) {
                            eng.maybe_shrink_kv_to_init();
                            slot_cache.reset_all();
                        }
                        eng.ensure_kv_capacity(static_cast<int>(prompt.size()) + 4);
                        first0 = eng.prefill_slot(src_slot, prompt, /*append=*/false, temp, top_p, seeds[0], &lp0);
                        slot_cache.on_prefill_slot(src_slot, /*append=*/false, prompt, eng.slot_pos[src_slot], &req_img_metas);
                    }
                }
                std::vector<int> first_toks(G, first0);
                std::vector<float> first_lps(G, lp0);
                if (G > 1) {
                    std::vector<float> v_temp(G, temp), v_topp(G, top_p);
                    eng.sample_last_logits_broadcast(
                        G, v_temp, v_topp, seeds, static_cast<uint32_t>(prompt.size() - 1),
                        first_toks, first_lps);
                }
                double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

                // 2. Zero-recompute GPU D2D prefix fork src_slot -> phys_slots[1..G-1] (0 forks when G==1!)
                auto t_fk0 = std::chrono::steady_clock::now();
                for (int b = 1; b < G; ++b) {
                    eng.fork_slot(src_slot, phys_slots[b]);
                    slot_cache.on_fork_slot(src_slot, phys_slots[b], eng.slot_pos[src_slot], eng.slot_pos[phys_slots[b]]);
                }
                if (G > 1) INKD_CUDA_CHECK(cudaStreamSynchronize(eng.compute_stream));
                double fork_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fk0).count();

                fprintf(stdout, "PREFILL_BATCH %zu %.2f %.3f cached_tok=%zu delta_tok=%zu\n",
                        prompt.size(), pf_ms, fork_ms, cached_tok, delta_tok);
                fflush(stdout);

                // 3. Continuous active-slot decode loop (drops finished slots immediately, keeps per-slot prefix cache exact!)
                std::vector<std::vector<int>> emitted_ids(G);
                std::vector<std::vector<float>> emitted_lps(G);
                std::vector<std::string> reasons(G, "length");
                std::vector<bool> done(G, false);
                std::vector<int> cur_tok(G, 0);
                for (int b = 0; b < G; ++b) {
                    emitted_ids[b].reserve(std::min(max_tokens, 8192));
                    emitted_lps[b].reserve(std::min(max_tokens, 8192));
                    emitted_ids[b].push_back(first_toks[b]);
                    emitted_lps[b].push_back(first_lps[b]);
                    cur_tok[b] = first_toks[b];
                    if (first_toks[b] == eos_id) {
                        done[b] = true;
                        reasons[b] = "stop";
                    } else if (max_tokens <= 1) {
                        done[b] = true;
                        reasons[b] = "length";
                    }
                }

                auto t_dec0 = std::chrono::steady_clock::now();
                const uint64_t hits0 = eng.expert_store.stat_vram_hits;
                const uint64_t misses0 = eng.expert_store.stat_ram_misses;
                const uint64_t swaps0 = eng.expert_store.stat_swaps;
                const uint64_t h2d0 = eng.expert_store.stat_h2d_bytes;
                const uint64_t la_pf0 = eng.expert_store.stat_la_prefetched;
                const uint64_t la_ht0 = eng.expert_store.stat_la_hits;
                int dec_steps = 0;
                uint64_t active_slots_sum = 0;
                std::vector<int> active_rollouts, active_slots, active_toks, next_toks;
                std::vector<float> active_temps, active_topps, next_lps;
                std::vector<uint64_t> active_seeds;
                while (true) {
                    active_rollouts.clear();
                    active_slots.clear();
                    active_toks.clear();
                    active_temps.clear();
                    active_topps.clear();
                    active_seeds.clear();
                    for (int b = 0; b < G; ++b) {
                        if (done[b]) continue;
                        const int sl = phys_slots[b];
                        if (static_cast<int>(emitted_ids[b].size()) >= max_tokens ||
                            eng.slot_pos[sl] + 2 >= 1048576) {
                            done[b] = true;
                            reasons[b] = "length";
                            continue;
                        }
                        eng.ensure_kv_capacity(eng.slot_pos[sl] + 2);
                        active_rollouts.push_back(b);
                        active_slots.push_back(sl);
                        active_toks.push_back(cur_tok[b]);
                        active_temps.push_back(temp);
                        active_topps.push_back(top_p);
                        active_seeds.push_back(seeds[b]);
                    }
                    if (active_slots.empty()) break;

                    dec_steps++;
                    active_slots_sum += static_cast<uint64_t>(active_slots.size());
                    eng.decode_step_batch(
                        active_slots, active_toks, active_temps, active_topps, active_seeds,
                        next_toks, next_lps);

                    for (size_t k = 0; k < active_slots.size(); ++k) {
                        const int b = active_rollouts[k];
                        const int sl = active_slots[k];
                        slot_cache.on_step_slot(sl, active_toks[k], eng.slot_pos[sl]);
                        int nt = next_toks[k];
                        float lp = next_lps[k];
                        emitted_ids[b].push_back(nt);
                        emitted_lps[b].push_back(lp);
                        cur_tok[b] = nt;
                        if (nt == eos_id) {
                            done[b] = true;
                            reasons[b] = "stop";
                        } else if (static_cast<int>(emitted_ids[b].size()) >= max_tokens) {
                            done[b] = true;
                            reasons[b] = "length";
                        }
                    }
                }
                double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                const uint64_t dhits = eng.expert_store.stat_vram_hits - hits0;
                const uint64_t dmisses = eng.expert_store.stat_ram_misses - misses0;
                const uint64_t dswaps = eng.expert_store.stat_swaps - swaps0;
                const uint64_t dh2d = eng.expert_store.stat_h2d_bytes - h2d0;
                const uint64_t dla_pf = eng.expert_store.stat_la_prefetched - la_pf0;
                const uint64_t dla_ht = eng.expert_store.stat_la_hits - la_ht0;
                const double vram_hit_pct = (dhits + dmisses > 0) ? (100.0 * static_cast<double>(dhits) / static_cast<double>(dhits + dmisses)) : 100.0;
                const double avg_cold_misses = (dec_steps > 0) ? (static_cast<double>(dmisses) / static_cast<double>(dec_steps * kNumLayers)) : 0.0;
                const double ms_per_step = (dec_steps > 0) ? (dec_ms / static_cast<double>(dec_steps)) : 0.0;
                const double avg_active = (dec_steps > 0) ? (static_cast<double>(active_slots_sum) / static_cast<double>(dec_steps)) : static_cast<double>(G);
                const double eff_h2d_gbs = (dec_ms > 0.0) ? (static_cast<double>(dh2d) / (dec_ms * 1e6)) : 0.0;

                size_t total_tok = 0;
                for (int b = 0; b < G; ++b) {
                    total_tok += emitted_ids[b].size();
                    fprintf(stdout, "SLOT_BATCH %d %s %zu ", b, reasons[b].c_str(), emitted_ids[b].size());
                    for (size_t i = 0; i < emitted_ids[b].size(); ++i) {
                        if (i > 0) fputc(',', stdout);
                        fprintf(stdout, "%d", emitted_ids[b][i]);
                    }
                    fputc(' ', stdout);
                    for (size_t i = 0; i < emitted_lps[b].size(); ++i) {
                        if (i > 0) fputc(',', stdout);
                        fprintf(stdout, "%.6f", emitted_lps[b][i]);
                    }
                    fputc('\n', stdout);
                }
                double agg_tps = total_tok / std::max(dec_ms / 1000.0, 1e-6);
                fprintf(stdout, "DONE_BATCH %d %zu %.2f %.2f %.2f %.2f %.2f %.2f\n",
                        G, total_tok, dec_ms, agg_tps, ms_per_step, vram_hit_pct, avg_cold_misses, avg_active);
                fflush(stdout);
                fprintf(stderr,
                        "[inkd-worker] GEN_BATCH telemetry: G=%d active_slots=%.2f steps=%d prompt=%zu "
                        "cached_tok=%zu delta_tok=%zu (src_slot=%d, pf=%.1fms, fork=%.3fms) | "
                        "gen=%zu tok in %.2fs (%.1f tok/s agg, %.2f ms/step) | "
                        "vram_hit=%.1f%% avg_cold_misses/layer=%.2f swaps=%llu h2d=%.2fGB (%.1f GB/s eff)",
                        G, avg_active, dec_steps, prompt.size(),
                        cached_tok, delta_tok, src_slot, pf_ms, fork_ms,
                        total_tok, dec_ms / 1000.0, agg_tps, ms_per_step,
                        vram_hit_pct, avg_cold_misses, static_cast<unsigned long long>(dswaps),
                        static_cast<double>(dh2d) / 1e9, eff_h2d_gbs);
                if (eng.cfg.lookahead_max > 0 || dla_pf > 0) {
                    const double la_hit_pct = (dla_pf > 0) ? (100.0 * static_cast<double>(dla_ht) / static_cast<double>(dla_pf)) : 0.0;
                    const double la_rec_pct = (dmisses > 0) ? (100.0 * static_cast<double>(dla_ht) / static_cast<double>(dmisses)) : 0.0;
                    fprintf(stderr, " | la_hit=%.1f%% (%llu/%llu) la_rec=%.1f%%",
                            la_hit_pct, static_cast<unsigned long long>(dla_ht),
                            static_cast<unsigned long long>(dla_pf), la_rec_pct);
                }
                fprintf(stderr, "\n");
            } catch (const std::exception& e) {
                staged_img_spans.clear();
                eng.clear_pending_img_spans();
                eng.reset_state();
                slot_cache.reset_all();
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("BANK_OPEN_BIN ", 0) == 0) {
            int bank_opened = -1;
            try {
                // Format: BANK_OPEN_BIN <bank:0|1> <max_tokens> <eos_id> <temp> <top_p> <seed> <n_prompt> [pin_ckpt:0|1]\n<n_prompt * int32_t LE>
                std::istringstream iss(line.substr(14));
                int bank = 0;
                int max_tokens = 2048;
                int eos_id = 200006;
                float temp = 0.0f;
                float top_p = 0.95f;
                uint64_t seed = 42;
                size_t n_prompt = 0;
                int pin_ckpt_i = 0;
                if (!(iss >> bank >> max_tokens >> eos_id >> temp >> top_p >> seed >> n_prompt)) {
                    fprintf(stdout, "ERR bad BANK_OPEN_BIN header\n");
                    fflush(stdout);
                    continue;
                }
                iss >> pin_ckpt_i;
                std::vector<int> prompt(n_prompt);
                if (n_prompt > 0) {
                    if (!std::cin.read(reinterpret_cast<char*>(prompt.data()),
                                       static_cast<std::streamsize>(n_prompt * sizeof(int)))) {
                        fprintf(stderr, "[inkd-worker] EOF while reading BANK_OPEN_BIN payload (%zu ints)\n", n_prompt);
                        break;
                    }
                }
                std::vector<PendingImageSpan> req_img_spans;
                req_img_spans.swap(staged_img_spans);

                if (cfg.num_slots != 1) {
                    fprintf(stdout, "ERR BANK_OPEN_BIN requires num_slots==1\n");
                    fflush(stdout);
                    continue;
                }
                if (bank < 0 || bank > 1) {
                    fprintf(stdout, "ERR invalid bank %d\n", bank);
                    fflush(stdout);
                    continue;
                }
                if (bank == 1 && !eng.has_scratch_bank()) {
                    fprintf(stdout, "ERR Bank 1 scratch bank not allocated\n");
                    fflush(stdout);
                    continue;
                }
                if (eng.has_elastic_bank1()) eng.switch_kv_bank(0);
                if (bank_sessions[bank].active) {
                    fprintf(stdout, "ERR bank %d already has an active session\n", bank);
                    fflush(stdout);
                    continue;
                }
                if (prompt.empty()) {
                    fprintf(stdout, "ERR empty prompt\n");
                    fflush(stdout);
                    continue;
                }
                const int bank_limit = (bank == 1) ? eng.scratch_context_limit : eng.main_max_context_limit();
                if (static_cast<int>(prompt.size()) + 4 >= bank_limit) {
                    fprintf(stdout, "ERR prompt exceeds bank %d max_context (%zu >= %d)\n", bank, prompt.size(), bank_limit);
                    fflush(stdout);
                    continue;
                }
                bool img_ok = true;
                for (const auto& sp : req_img_spans) {
                    const uint64_t end_p = static_cast<uint64_t>(sp.meta.start_pos) + static_cast<uint64_t>(sp.meta.num_tokens);
                    if (end_p > prompt.size()) {
                        fprintf(stdout, "ERR image span [%u..%llu) exceeds prompt length %zu\n",
                                sp.meta.start_pos, static_cast<unsigned long long>(end_p), prompt.size());
                        fflush(stdout);
                        img_ok = false;
                        break;
                    }
                }
                if (!img_ok) continue;

                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                SlotPrefixCache& active_cache = (bank == 1) ? scratch_slot_cache : slot_cache;

                BankSession& sess = bank_sessions[bank];
                sess.reset();
                bank_opened = bank;
                sess.active = true;
                sess.phase = BankSession::Phase::PREFILLING;
                sess.bank = bank;
                sess.max_tokens = std::max(1, max_tokens);
                sess.eos_id = eos_id;
                sess.temp = temp;
                sess.top_p = top_p;
                sess.seed = seed;
                sess.rng.seed(seed);
                sess.use_mtp_now = cfg.enable_mtp;
                sess.use_mtp_sampled = sess.use_mtp_now && !mtp_greedy_mode && (temp > 1e-5f);
                sess.need_logits = sess.use_mtp_sampled || (!sess.use_mtp_now && (temp > 1e-5f));
                sess.pin_ckpt = (pin_ckpt_i != 0) && req_img_spans.empty();
                sess.prompt = std::move(prompt);
                sess.req_img_metas = extract_image_span_metas(req_img_spans);
                sess.req_img_spans = std::move(req_img_spans);

                SlotPrefixMatch pm{};
                if (sess.use_mtp_now) {
                    if (eng.mtp_pos == eng.slot_pos[0]) {
                        pm = active_cache.find_best_prefix_slot(sess.prompt, eng.slot_pos, /*slot_zero_only=*/true, &sess.req_img_metas);
                    }
                } else {
                    pm = active_cache.find_best_prefix_slot(sess.prompt, eng.slot_pos, /*slot_zero_only=*/false, &sess.req_img_metas);
                }
                const bool live_hit = (pm.slot >= 0);
                int ckpt_idx = -1;
                if (!live_hit) {
                    ckpt_idx = eng.find_best_prompt_checkpoint(sess.prompt, sess.req_img_metas);
                }
                const bool ckpt_hit = (ckpt_idx >= 0);
                sess.cache_hit = live_hit || ckpt_hit;
                sess.cached_n = live_hit
                    ? pm.matched_len
                    : (ckpt_hit ? eng.prompt_ckpts[ckpt_idx].tokens.size() : 0ul);
                sess.cache_src = live_hit ? "live" : (ckpt_hit ? "ckpt" : "none");
                sess.live_len = active_cache.tokens[0].size();
                sess.lcp_live = (!sess.cache_hit && sess.live_len > 0)
                    ? active_cache.compute_lcp(0, sess.prompt, &sess.req_img_metas)
                    : 0ul;

                if (live_hit) {
                    eng.ensure_kv_capacity(static_cast<int>(sess.prompt.size()) + 4);
                    sess.prefill_toks.assign(sess.prompt.begin() + sess.cached_n, sess.prompt.end());
                    sess.prefill_append_mode = true;
                } else if (ckpt_hit) {
                    eng.restore_prompt_checkpoint(ckpt_idx);
                    active_cache.tokens[0] = eng.prompt_ckpts[ckpt_idx].tokens;
                    active_cache.img_spans[0] = eng.prompt_ckpts[ckpt_idx].img_spans;
                    active_cache.touch(0);
                    eng.ensure_kv_capacity(static_cast<int>(sess.prompt.size()) + 4);
                    sess.prefill_toks.assign(sess.prompt.begin() + sess.cached_n, sess.prompt.end());
                    sess.prefill_append_mode = true;
                } else {
                    if (bank == 0 && eng.global_ring > eng.kv_init_ring &&
                        static_cast<int>(sess.prompt.size()) + 4096 < eng.kv_init_ring) {
                        eng.maybe_shrink_kv_to_init();
                        active_cache.reset_all();
                    } else {
                        eng.clear_prompt_checkpoints();
                        eng.reset_slot(0);
                        active_cache.reset_slot(0);
                    }
                    eng.ensure_kv_capacity(static_cast<int>(sess.prompt.size()) + 4);
                    sess.prefill_toks = sess.prompt;
                    sess.prefill_append_mode = false;
                    if (bank == 1 && sess.lcp_live >= 2048 && sess.lcp_live < sess.prompt.size() && sess.req_img_metas.empty()) {
                        sess.prefill_auto_ckpt_off = sess.lcp_live;
                        sess.prefill_auto_ckpt_pin = false;
                        sess.prefill_auto_ckpt_done = false;
                    }
                }

                // When the prompt contains images, pin a checkpoint strictly BEFORE the earliest image span
                // so releasing transient screenshots on a later turn restores in ~4 ms instead of a full 0->N miss!
                if (!sess.req_img_metas.empty()) {
                    const size_t pre_img_pos = find_pre_image_ckpt_pos(
                        sess.prompt, sess.req_img_metas, kTokUserMsg, kTokContentImage);
                    if (pre_img_pos >= 256 && pre_img_pos < sess.prompt.size()) {
                        if (pre_img_pos > sess.cached_n) {
                            sess.prefill_auto_ckpt_off = pre_img_pos - sess.cached_n;
                            sess.prefill_auto_ckpt_pin = true;
                            sess.prefill_auto_ckpt_done = false;
                        } else if (pre_img_pos == sess.cached_n &&
                                   active_cache.tokens[0].size() == pre_img_pos &&
                                   eng.slot_pos[0] == static_cast<int>(pre_img_pos)) {
                            eng.save_prompt_checkpoint(
                                active_cache.tokens[0], active_cache.img_spans[0], /*pin_boundary=*/true);
                        }
                    }
                }

                if (eng.shadow_kv_active) {
                    eng.shadow_kv.sync_stats(eng.compute_stream);
                    sess.skv_hits0 = eng.shadow_kv.stat_hits;
                    sess.skv_misses0 = eng.shadow_kv.stat_misses;
                    sess.skv_ovf0 = eng.shadow_kv.stat_overflow_pages;
                    sess.skv_h2d0 = eng.shadow_kv.stat_h2d_bytes;
                }
                sess.t_pf0 = std::chrono::steady_clock::now();
                fprintf(stdout, "BOPEN %d %zu %zu %s %zu\n",
                        bank, sess.prompt.size(), sess.cached_n, sess.cache_src.c_str(), sess.prefill_toks.size());
                fflush(stdout);
            } catch (const std::exception& e) {
                if (bank_opened >= 0 && bank_opened <= 1) {
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank_opened);
                    eng.reset_slot(0);
                    ((bank_opened == 1) ? scratch_slot_cache : slot_cache).reset_slot(0);
                    bank_sessions[bank_opened].reset();
                }
                staged_img_spans.clear();
                eng.clear_pending_img_spans();
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("BANK_PREFILL ", 0) == 0) {
            int bank = -1;
            try {
                // Format: BANK_PREFILL <bank:0|1> <max_chunk>
                std::istringstream iss(line.substr(13));
                int max_chunk = cfg.max_batch_rows;
                if (!(iss >> bank >> max_chunk)) throw std::runtime_error("Malformed BANK_PREFILL arguments");
                if (bank < 0 || bank > 1 || !bank_sessions[bank].active ||
                    bank_sessions[bank].phase != BankSession::Phase::PREFILLING) {
                    throw std::runtime_error("BANK_PREFILL: bank not in PREFILLING state");
                }
                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                SlotPrefixCache& active_cache = (bank == 1) ? scratch_slot_cache : slot_cache;
                BankSession& sess = bank_sessions[bank];

                const size_t n_new = sess.prefill_toks.size();
                const size_t rem = n_new - sess.prefill_off;
                const bool allow_lm = (eng.num_slots == 1 && sess.req_img_spans.empty() && cfg.layer_major_rows > cfg.max_batch_rows);
                const int max_step_cap = allow_lm ? cfg.layer_major_rows : cfg.max_batch_rows;
                size_t step_sz = static_cast<size_t>(std::max(1, std::min(max_chunk, max_step_cap)));
                size_t chunk_len = std::min(step_sz, rem);
                bool hit_auto_ckpt_boundary = false;
                if (sess.prefill_auto_ckpt_off > 0 && !sess.prefill_auto_ckpt_done &&
                    sess.prefill_off < sess.prefill_auto_ckpt_off) {
                    const size_t to_ckpt = sess.prefill_auto_ckpt_off - sess.prefill_off;
                    if (chunk_len >= to_ckpt) {
                        chunk_len = to_ckpt;
                        hit_auto_ckpt_boundary = true;
                    }
                }
                const bool mtp_ring_capped = eng.shadow_kv_active || (bank == 1);
                if (allow_lm && eng.cfg.enable_mtp && mtp_ring_capped && !hit_auto_ckpt_boundary) {
                    const size_t rem_ref = (sess.prefill_auto_ckpt_off > 0 && !sess.prefill_auto_ckpt_done &&
                                            sess.prefill_off < sess.prefill_auto_ckpt_off)
                        ? (sess.prefill_auto_ckpt_off - sess.prefill_off) : rem;
                    const size_t mtp_win = static_cast<size_t>(kMtpShadowGlobalWin);
                    if (rem_ref <= mtp_win) {
                        chunk_len = std::min(chunk_len, static_cast<size_t>(cfg.max_batch_rows));
                    } else if (rem_ref - chunk_len < mtp_win) {
                        chunk_len = rem_ref - mtp_win;
                    }
                }
                const bool is_last = (sess.prefill_off + chunk_len == n_new);
                const size_t rem_after = n_new - (sess.prefill_off + chunk_len);
                bool skip_mtp = false;
                if (sess.prefill_auto_ckpt_off > 0 && !sess.prefill_auto_ckpt_done) {
                    const size_t rem_after_ckpt = sess.prefill_auto_ckpt_off - (sess.prefill_off + chunk_len);
                    skip_mtp = mtp_ring_capped && (rem_after_ckpt >= static_cast<size_t>(kMtpShadowGlobalWin));
                } else {
                    skip_mtp = mtp_ring_capped && (rem_after >= static_cast<size_t>(kMtpShadowGlobalWin));
                }
                if (skip_mtp) sess.used_skip_mtp = true;

                const uint64_t pf_exp_h2d0 = eng.expert_store.stat_h2d_bytes;
                const uint64_t pf_slab_h2d0 = eng.shadow_kv_active ? eng.shadow_kv.stat_slab_h2d_bytes : 0ull;

                std::vector<int> chunk_vec(
                    sess.prefill_toks.begin() + sess.prefill_off,
                    sess.prefill_toks.begin() + sess.prefill_off + chunk_len);

                int next_tok = 0;
                {
                    struct SwapImgGuard {
                        InklingEngine& e;
                        std::vector<PendingImageSpan>& src;
                        SwapImgGuard(InklingEngine& eng_ref, std::vector<PendingImageSpan>& s_ref)
                            : e(eng_ref), src(s_ref) {
                            e.pending_img_spans.swap(src);
                            e.pending_img_slot = 0;
                        }
                        ~SwapImgGuard() {
                            e.pending_img_spans.swap(src);
                            e.pending_img_slot = 0;
                        }
                    } img_guard(eng, sess.req_img_spans);
                    const size_t l47_rem_ref = (sess.prefill_auto_ckpt_off > 0 && !sess.prefill_auto_ckpt_done)
                        ? (sess.prefill_auto_ckpt_off - (sess.prefill_off + chunk_len)) : rem_after;
                    const size_t l47_guard = (eng.cfg.enable_mtp && mtp_ring_capped) ? static_cast<size_t>(kMtpShadowGlobalWin + 4) : 4ul;
                    const bool skip_l47 = !is_last && (l47_rem_ref >= l47_guard) && (!eng.cfg.enable_mtp || skip_mtp);
                    next_tok = eng.prefill_continue(chunk_vec, (is_last && sess.need_logits) ? logits.data() : nullptr, skip_mtp, skip_l47);
                }

                sess.pf_exp_h2d += (eng.expert_store.stat_h2d_bytes - pf_exp_h2d0);
                if (eng.shadow_kv_active) {
                    sess.pf_slab_h2d += (eng.shadow_kv.stat_slab_h2d_bytes - pf_slab_h2d0);
                }
                const bool append_this = sess.prefill_append_mode || (sess.prefill_off > 0);
                active_cache.on_prefill_slot(0, append_this, chunk_vec, eng.slot_pos[0], &sess.req_img_metas);
                sess.prefill_off += chunk_len;

                if (hit_auto_ckpt_boundary) {
                    sess.prefill_auto_ckpt_done = true;
                    const size_t expected_pos = sess.cached_n + sess.prefill_auto_ckpt_off;
                    if (active_cache.tokens[0].size() == expected_pos) {
                        eng.save_prompt_checkpoint(
                            active_cache.tokens[0], active_cache.img_spans[0], sess.prefill_auto_ckpt_pin);
                    }
                }

                const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sess.t_pf0).count();
                const size_t done_new = sess.prefill_off;
                const size_t done_total = sess.cached_n + done_new;
                const size_t total_n = sess.prompt.size();
                const double tps = (el_s > 1e-4) ? (static_cast<double>(done_new) / el_s) : 0.0;
                const size_t rem_tot = (total_n > done_total) ? (total_n - done_total) : 0ul;
                const long long eta_ms = (rem_tot == 0) ? 0ll
                    : ((tps > 1.0) ? static_cast<long long>((static_cast<double>(rem_tot) / tps) * 1000.0) : -1ll);

                if (!is_last) {
                    fprintf(stdout, "BPROG %d %zu %zu %zu %s %.1f %lld\n",
                            bank, done_total, total_n, sess.cached_n, sess.cache_src.c_str(), tps, eta_ms);
                    fflush(stdout);
                } else {
                    // Ensure straddling multimodal spans are recorded cleanly once full prompt is cached
                    if (!sess.req_img_metas.empty() && active_cache.tokens[0].size() == total_n) {
                        active_cache.img_spans[0] = sess.req_img_metas;
                    }
                    int cur = sess.need_logits ? sample_top_p(logits, sess.temp, sess.top_p, sess.rng) : next_tok;
                    sess.pf_ms = el_s * 1000.0;
                    sess.cur = cur;
                    sess.req_img_spans.clear();
                    sess.prefill_toks.clear();
                    sess.emitted.reserve(std::min(sess.max_tokens, 32768));
                    sess.emitted.push_back(cur);
                    sess.in_thinking = (!sess.prompt.empty() && sess.prompt.back() == kTokContentThink);
                    sess.in_tool_call = (!sess.prompt.empty() &&
                                         (sess.prompt.back() == kTokContentToolJson || sess.prompt.back() == kTokContentToolText));
                    sess.track_block_tok(cur, sess.emitted.size());

                    if (total_n >= 256 && active_cache.tokens[0].size() == total_n) {
                        eng.save_prompt_checkpoint(active_cache.tokens[0], active_cache.img_spans[0], sess.pin_ckpt);
                    }
                    if (eng.shadow_kv_active) {
                        eng.shadow_kv.sync_stats(eng.compute_stream);
                        sess.skv_dec_hits0 = eng.shadow_kv.stat_hits;
                        sess.skv_dec_misses0 = eng.shadow_kv.stat_misses;
                    }
                    if (cfg.enable_mtp && cfg.suffix_draft) {
                        eng.suffix_index.sync(active_cache.tokens[0]);
                    }
                    sess.t_dec0 = std::chrono::steady_clock::now();
                    sess.phase = BankSession::Phase::DECODING;
                    if (!(bank_sessions[0].active && bank_sessions[0].phase == BankSession::Phase::PREFILLING) &&
                        !(bank_sessions[1].active && bank_sessions[1].phase == BankSession::Phase::PREFILLING)) {
                        eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                    }

                    const bool is_done = (cur == sess.eos_id) || (sess.max_tokens <= 1);
                    const std::string finish_reason = (cur == sess.eos_id) ? "stop" : "length";
                    const double pf_ms_out = sess.pf_ms;
                    const size_t cached_out = sess.cached_n;
                    if (is_done) {
                        finalize_bank_session(sess, finish_reason, "");
                    }
                    fprintf(stdout, "BPREFILL %d %zu %zu %.2f %d %d %s\n",
                            bank, total_n, cached_out, pf_ms_out, cur, is_done ? 1 : 0,
                            is_done ? finish_reason.c_str() : "-");
                    fflush(stdout);
                }
            } catch (const std::exception& e) {
                if (bank >= 0 && bank <= 1) {
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                    eng.clear_pending_img_spans();
                    eng.reset_slot(0);
                    ((bank == 1) ? scratch_slot_cache : slot_cache).reset_slot(0);
                    bank_sessions[bank].reset();
                    if (!(bank_sessions[0].active && bank_sessions[0].phase == BankSession::Phase::PREFILLING) &&
                        !(bank_sessions[1].active && bank_sessions[1].phase == BankSession::Phase::PREFILLING)) {
                        eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                    }
                }
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("BANK_STEP ", 0) == 0) {
            int bank = -1;
            try {
                // Format: BANK_STEP <bank:0|1>
                bank = std::stoi(line.substr(10));
                if (bank < 0 || bank > 1 || !bank_sessions[bank].active ||
                    bank_sessions[bank].phase != BankSession::Phase::DECODING) {
                    throw std::runtime_error("BANK_STEP: bank not in DECODING state");
                }
                if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                SlotPrefixCache& active_cache = (bank == 1) ? scratch_slot_cache : slot_cache;
                BankSession& sess = bank_sessions[bank];

                std::vector<int> step_toks;
                step_toks.reserve(10);
                bool done_now = false;
                std::string finish_reason = "length";
                std::string log_reason;

                const int step_need = eng.cur_pos + (sess.use_mtp_now ? (mtp_depth + 2) : 2);
                if (static_cast<int>(sess.emitted.size()) >= sess.max_tokens || step_need >= eng.max_context_limit) {
                    done_now = true;
                    finish_reason = "length";
                } else {
                    const uint64_t h0 = eng.expert_store.stat_vram_hits;
                    const uint64_t m0 = eng.expert_store.stat_ram_misses;
                    const uint64_t h2d0 = eng.expert_store.stat_h2d_bytes;
                    const uint64_t sw0 = eng.expert_store.stat_swaps;
                    const uint64_t lp0 = eng.expert_store.stat_la_prefetched;
                    const uint64_t lh0 = eng.expert_store.stat_la_hits;
                    const SpecStats sp0 = eng.spec_stats;

                    eng.ensure_kv_capacity(step_need);
                    if (sess.use_mtp_now && sess.break_steps_left == 0) {
                        const int rem = sess.max_tokens - static_cast<int>(sess.emitted.size());
                        const int pos_before = eng.cur_pos;
                        auto acc = sess.use_mtp_sampled
                            ? eng.decode_step_mtp_sampled(sess.cur, mtp_depth, sess.temp, sess.top_p, sess.rng, sess.eos_id, rem)
                            : eng.decode_step_mtp(sess.cur, mtp_depth, sess.eos_id, rem);
                        sess.mtp_steps++;
                        active_cache.on_mtp_step(0, sess.cur, acc, pos_before, eng.cur_pos);
                        for (size_t k = 0; k < acc.size(); ++k) {
                            step_toks.push_back(acc[k]);
                            sess.emitted.push_back(acc[k]);
                            sess.track_block_tok(acc[k], sess.emitted.size());
                            sess.cur = acc[k];
                            if (acc[k] == sess.eos_id) {
                                done_now = true;
                                finish_reason = "stop";
                                break;
                            }
                        }
                    } else {
                        const bool sample_step = (sess.break_steps_left > 0) || (sess.temp > 1e-5f);
                        const float st_temp = (sess.break_steps_left > 0) ? std::max(1.0f, sess.temp) : sess.temp;
                        const float st_topp = (sess.break_steps_left > 0) ? 0.95f : sess.top_p;
                        bool did_suffix = false;
                        if (sess.break_steps_left == 0 && cfg.enable_mtp && cfg.suffix_draft &&
                            eng.cur_pos + std::min(mtp_depth, 6) + 2 < eng.max_context_limit) {
                            eng.ensure_kv_capacity(eng.cur_pos + std::min(mtp_depth, 6) + 2);
                            const int rem = sess.max_tokens - static_cast<int>(sess.emitted.size());
                            const int pos_before = eng.cur_pos;
                            auto acc = eng.decode_step_suffix_sampled(
                                sess.cur, std::min(mtp_depth, 6), st_temp, st_topp, sess.rng, sess.eos_id, rem);
                            if (!acc.empty()) {
                                did_suffix = true;
                                sess.mtp_steps++;
                                active_cache.on_mtp_step(0, sess.cur, acc, pos_before, eng.cur_pos);
                                for (size_t k = 0; k < acc.size(); ++k) {
                                    step_toks.push_back(acc[k]);
                                    sess.emitted.push_back(acc[k]);
                                    sess.track_block_tok(acc[k], sess.emitted.size());
                                    sess.cur = acc[k];
                                    if (acc[k] == sess.eos_id) {
                                        done_now = true;
                                        finish_reason = "stop";
                                        break;
                                    }
                                }
                            }
                        }
                        if (!did_suffix) {
                            if (sess.break_steps_left > 0) sess.break_steps_left--;
                            int nxt = eng.decode_step(sess.cur, sample_step ? logits.data() : nullptr);
                            active_cache.on_step_slot(0, sess.cur, eng.cur_pos);
                            if (sess.forbid_think_next) {
                                sess.forbid_think_next = false;
                                if (static_cast<size_t>(kTokContentThink) < logits.size()) logits[kTokContentThink] = -1e30f;
                                if (static_cast<size_t>(sess.eos_id) < logits.size()) logits[sess.eos_id] = -1e30f;
                                if (static_cast<size_t>(kTokEndMsg) < logits.size()) logits[kTokEndMsg] = -1e30f;
                                if (static_cast<size_t>(kTokModelMsg) < logits.size()) logits[kTokModelMsg] = -1e30f;
                            }
                            if (sample_step) nxt = sample_top_p(logits, st_temp, st_topp, sess.rng);
                            step_toks.push_back(nxt);
                            sess.emitted.push_back(nxt);
                            sess.track_block_tok(nxt, sess.emitted.size());
                            sess.cur = nxt;
                            if (nxt == sess.eos_id) {
                                done_now = true;
                                finish_reason = "stop";
                            }
                        }
                    }

                    // Repeat-loop guard (identical to GEN_BIN)
                    if (!done_now) {
                        const RepeatLoopHit rep = detect_repeat_loop(
                            sess.emitted, sess.rep_scan_start, sess.ngram_scan_start, sess.in_tool_call);
                        if (rep.found) {
                            const char* kind = rep.ngram ? "ngram" : "cycle";
                            if (sess.in_thinking && !sess.forced_think_exit &&
                                eng.cur_pos + 6 < eng.max_context_limit &&
                                static_cast<int>(sess.emitted.size()) + 4 < sess.max_tokens) {
                                fprintf(stderr,
                                        "[inkd-worker] Exact repetition loop inside thinking [b%d] (%s P=%zu reps=%zu at gen=%zu) -> exiting thinking (allowing tool or text)\n",
                                        bank, kind, rep.period, rep.reps, sess.emitted.size());
                                eng.ensure_kv_capacity(eng.cur_pos + 6);
                                eng.decode_step(sess.cur, nullptr);
                                active_cache.on_step_slot(0, sess.cur, eng.cur_pos);
                                eng.decode_step(kTokEndMsg, nullptr);
                                active_cache.on_step_slot(0, kTokEndMsg, eng.cur_pos);
                                sess.emitted.push_back(kTokEndMsg);
                                sess.emitted.push_back(kTokModelMsg);
                                step_toks.push_back(kTokEndMsg);
                                step_toks.push_back(kTokModelMsg);
                                sess.cur = kTokModelMsg;
                                sess.in_thinking = false;
                                sess.in_tool_call = false;
                                sess.forced_think_exit = true;
                                sess.forbid_think_next = true;
                                sess.rep_scan_start = sess.emitted.size();
                                sess.ngram_scan_start = sess.emitted.size();
                                sess.break_steps_left = 4;
                            } else {
                                fprintf(stderr,
                                        "[inkd-worker] Exact repetition loop detected [b%d] (%s P=%zu reps=%zu at gen=%zu, in_think=%d, in_tool=%d) -> stopping cleanly\n",
                                        bank, kind, rep.period, rep.reps, sess.emitted.size(),
                                        sess.in_thinking ? 1 : 0, sess.in_tool_call ? 1 : 0);
                                done_now = true;
                                finish_reason = "stop";
                                log_reason = "rep_loop";
                            }
                        }
                    }

                    if (!done_now && static_cast<int>(sess.emitted.size()) >= sess.max_tokens) {
                        done_now = true;
                        finish_reason = "length";
                    }

                    sess.g_hits += (eng.expert_store.stat_vram_hits - h0);
                    sess.g_misses += (eng.expert_store.stat_ram_misses - m0);
                    sess.g_h2d += (eng.expert_store.stat_h2d_bytes - h2d0);
                    sess.g_swaps += (eng.expert_store.stat_swaps - sw0);
                    sess.g_la_pf += (eng.expert_store.stat_la_prefetched - lp0);
                    sess.g_la_ht += (eng.expert_store.stat_la_hits - lh0);
                    sess.spec_acc.copy_steps += (eng.spec_stats.copy_steps - sp0.copy_steps);
                    sess.spec_acc.copy_drafted += (eng.spec_stats.copy_drafted - sp0.copy_drafted);
                    sess.spec_acc.copy_accepted += (eng.spec_stats.copy_accepted - sp0.copy_accepted);
                    sess.spec_acc.h1_cuts += (eng.spec_stats.h1_cuts - sp0.h1_cuts);
                    sess.spec_acc.h1_rows_saved += (eng.spec_stats.h1_rows_saved - sp0.h1_rows_saved);
                }

                const size_t total_emitted = sess.emitted.size();
                const int mtp_steps_out = sess.mtp_steps;
                double dec_ms_out = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - sess.t_dec0).count();
                if (done_now) {
                    dec_ms_out = finalize_bank_session(sess, finish_reason, log_reason);
                }

                fprintf(stdout, "BTOK %d %d %s %zu %.2f %d ",
                        bank, done_now ? 1 : 0, done_now ? finish_reason.c_str() : "-",
                        total_emitted, dec_ms_out, mtp_steps_out);
                if (step_toks.empty()) {
                    fputc('-', stdout);
                } else {
                    for (size_t k = 0; k < step_toks.size(); ++k) {
                        if (k > 0) fputc(',', stdout);
                        fprintf(stdout, "%d", step_toks[k]);
                    }
                }
                fputc('\n', stdout);
                fflush(stdout);
            } catch (const std::exception& e) {
                if (bank >= 0 && bank <= 1) {
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                    eng.reset_slot(0);
                    ((bank == 1) ? scratch_slot_cache : slot_cache).reset_slot(0);
                    bank_sessions[bank].reset();
                    if (!(bank_sessions[0].active && bank_sessions[0].phase == BankSession::Phase::PREFILLING) &&
                        !(bank_sessions[1].active && bank_sessions[1].phase == BankSession::Phase::PREFILLING)) {
                        eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                    }
                }
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("BANK_ABORT ", 0) == 0) {
            try {
                const int bank = std::stoi(line.substr(11));
                if (bank < 0 || bank > 1) throw std::runtime_error("BANK_ABORT: invalid bank");
                BankSession& sess = bank_sessions[bank];
                if (sess.active) {
                    if (eng.has_scratch_bank() || eng.has_elastic_bank1()) eng.switch_kv_bank(bank);
                    SlotPrefixCache& active_cache = (bank == 1) ? scratch_slot_cache : slot_cache;
                    const bool need_reset = (sess.phase == BankSession::Phase::PREFILLING && sess.used_skip_mtp);
                    fprintf(stderr,
                            "[inkd-worker] req aborted [b%d]: phase=%d gen=%zu pos=%d reset=%d\n",
                            bank, static_cast<int>(sess.phase), sess.emitted.size(), eng.slot_pos[0], need_reset ? 1 : 0);
                    if (need_reset) {
                        eng.reset_slot(0);
                        active_cache.reset_slot(0);
                    }
                    sess.reset();
                    if (!(bank_sessions[0].active && bank_sessions[0].phase == BankSession::Phase::PREFILLING) &&
                        !(bank_sessions[1].active && bank_sessions[1].phase == BankSession::Phase::PREFILLING)) {
                        eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                    }
                }
                fprintf(stdout, "OK_ABORT %d\n", bank);
                fflush(stdout);
            } catch (const std::exception& e) {
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
            continue;
        }
        if (line.rfind("GEN_BIN ", 0) == 0 || line.rfind("GEN ", 0) == 0) {
            try {
                // Format:
                //   GEN_BIN <max_tokens> <eos_id> <temp> <top_p> <seed> <n_prompt>\n<n_prompt * int32_t LE>
                //   GEN <max_tokens> <eos_id> <temp> <top_p> <seed> <csv_ids>
                const bool is_bin = (line.rfind("GEN_BIN ", 0) == 0);
                std::istringstream iss(is_bin ? line.substr(8) : line.substr(4));
                int max_tokens = 2048;
                int eos_id = 200006;
                float temp = 0.0f;
                float top_p = 0.95f;
                uint64_t seed = 42;
                int bank_pref = -1; // -1=auto, 0=foreground(Bank 0), 1=background(Bank 1)
                int pin_ckpt_i = 0; // 1 = pin user-turn boundary checkpoint against tool-loop eviction
                int rl_mode_i = 0;  // 1 = emit exact target logprobs + B5 telemetry via TOK_TEL, no synthetic token injection
                std::vector<int> prompt;
                if (is_bin) {
                    size_t n_prompt = 0;
                    if (!(iss >> max_tokens >> eos_id >> temp >> top_p >> seed >> n_prompt)) {
                        fprintf(stdout, "ERR bad GEN_BIN header\n");
                        fflush(stdout);
                        continue;
                    }
                    iss >> bank_pref >> pin_ckpt_i >> rl_mode_i;
                    prompt.resize(n_prompt);
                    if (n_prompt > 0) {
                        if (!std::cin.read(reinterpret_cast<char*>(prompt.data()),
                                           static_cast<std::streamsize>(n_prompt * sizeof(int)))) {
                            fprintf(stderr, "[inkd-worker] EOF while reading GEN_BIN payload (%zu ints)\n", n_prompt);
                            break;
                        }
                    }
                } else {
                    std::string csv_ids;
                    iss >> max_tokens >> eos_id >> temp >> top_p >> seed;
                    std::getline(iss, csv_ids);
                    prompt = parse_csv_ids(csv_ids);
                }
                std::vector<PendingImageSpan> req_img_spans;
                req_img_spans.swap(staged_img_spans);
                if (prompt.empty()) {
                    fprintf(stdout, "ERR empty prompt\n");
                    fflush(stdout);
                    continue;
                }
                if (static_cast<int>(prompt.size()) + 4 >= 1048576) {
                    fprintf(stdout, "ERR prompt exceeds hard max_context (%zu >= 1048576)\n", prompt.size());
                    fflush(stdout);
                    continue;
                }
                for (const auto& sp : req_img_spans) {
                    const uint64_t end_p = static_cast<uint64_t>(sp.meta.start_pos) + static_cast<uint64_t>(sp.meta.num_tokens);
                    if (end_p > prompt.size()) {
                        fprintf(stdout, "ERR image span [%u..%llu) exceeds prompt length %zu\n",
                                sp.meta.start_pos, static_cast<unsigned long long>(end_p), prompt.size());
                        fflush(stdout);
                        req_img_spans.clear();
                        goto gen_next_cmd;
                    }
                }
                {
                const std::vector<ImageSpanMeta> req_img_metas = extract_image_span_metas(req_img_spans);

                const bool rl_mode = (rl_mode_i != 0);
                bool use_mtp_now = cfg.enable_mtp;
                bool use_mtp_sampled = use_mtp_now && (rl_mode || (!mtp_greedy_mode && (temp > 1e-5f)));
                bool need_logits = rl_mode || use_mtp_sampled || (!use_mtp_now && (temp > 1e-5f));
                std::mt19937_64 rng(seed);

                // Asymmetric 2-Bank KV routing (Bank 0 = 1M ShadowKV main session, Bank 1 = 32K pure-VRAM scratch side-calls).
                // Protects Bank 0's long main conversation KV cache from being wiped by short background helper calls!
                int target_bank = 0;
                if (eng.has_elastic_bank1()) {
                    eng.switch_kv_bank(0);
                } else if (eng.has_scratch_bank()) {
                    auto probe_bank_hit = [&](int bank, const SlotPrefixCache& sc) -> bool {
                        int sp[InklingEngine::kMaxSlotsCap] = {};
                        sp[0] = eng.bank_slot_pos0(bank);
                        const int mp = eng.bank_mtp_pos(bank);
                        if (!use_mtp_now || mp == sp[0]) {
                            SlotPrefixMatch m = sc.find_best_prefix_slot(prompt, sp, /*slot_zero_only=*/true, &req_img_metas);
                            if (m.slot >= 0) return true;
                        }
                        return eng.find_best_prompt_checkpoint_in_bank(bank, prompt, req_img_metas) >= 0;
                    };
                    const bool fits_scratch = (static_cast<int>(prompt.size()) + 2048 <= eng.scratch_context_limit);
                    const bool hit_b0 = probe_bank_hit(0, slot_cache);
                    const bool hit_b1 = fits_scratch && probe_bank_hit(1, scratch_slot_cache);
                    const int b0_len = static_cast<int>(slot_cache.tokens[0].size());
                    const bool promotes_over_tiny_b0 =
                        (b0_len > 0 && static_cast<int>(prompt.size()) >= 65536 &&
                         static_cast<int>(prompt.size()) > b0_len * 2);
                    if (!fits_scratch || hit_b0) {
                        target_bank = 0;
                    } else if (bank_pref == 0) {
                        // Active foreground main session (including freshly compacted <32K or 159K session replacing stale Bank 0):
                        // always route to Bank 0 (81K ShadowKV, NVMe-persisted, isolated from Bank-1 side-calls!).
                        target_bank = 0;
                    } else if (hit_b1) {
                        target_bank = 1;
                    } else if (bank_pref == 1) {
                        target_bank = 1;
                    } else if (promotes_over_tiny_b0) {
                        target_bank = 0;
                    } else if (b0_len > 0 || prompt.size() <= 32768) {
                        target_bank = 1;
                    } else {
                        target_bank = 0;
                    }
                    eng.switch_kv_bank(target_bank);
                }
                SlotPrefixCache& active_cache = (target_bank == 1) ? scratch_slot_cache : slot_cache;

                // Multi-slot exact strict KV prefix cache check + single-slot prompt-checkpoint rollback!
                // Order:
                //   (a) Exact live prefix (`active_cache.find_best_prefix_slot`, cache_src="live")
                //   (b) Exact prompt-checkpoint rollback (`eng.find_best_prompt_checkpoint`, cache_src="ckpt")
                //   (c) Full reset (`cache_src="none"`, logs exact lcp_live divergence index)
                SlotPrefixMatch pm{};
                if (use_mtp_now) {
                    if (eng.mtp_pos == eng.slot_pos[0]) {
                        pm = active_cache.find_best_prefix_slot(prompt, eng.slot_pos, /*slot_zero_only=*/true, &req_img_metas);
                    }
                } else {
                    pm = active_cache.find_best_prefix_slot(prompt, eng.slot_pos, /*slot_zero_only=*/false, &req_img_metas);
                }
                const bool live_hit = (pm.slot >= 0);
                int ckpt_idx = -1;
                if (!live_hit && eng.num_slots == 1) {
                    ckpt_idx = eng.find_best_prompt_checkpoint(prompt, req_img_metas);
                }
                const bool ckpt_hit = (ckpt_idx >= 0);
                const bool cache_hit = live_hit || ckpt_hit;
                const size_t cached_n = live_hit
                    ? pm.matched_len
                    : (ckpt_hit ? eng.prompt_ckpts[ckpt_idx].tokens.size() : 0ul);
                const char* cache_src = live_hit ? "live" : (ckpt_hit ? "ckpt" : "none");

                size_t lcp_live = 0;
                const size_t live_len = active_cache.tokens[0].size();
                if (!cache_hit && live_len > 0) {
                    lcp_live = active_cache.compute_lcp(0, prompt, &req_img_metas);
                }

                auto t_pf0 = std::chrono::steady_clock::now();
                const uint64_t pf_exp_h2d0 = eng.expert_store.stat_h2d_bytes;
                const uint64_t pf_slab_h2d0 = eng.shadow_kv_active ? eng.shadow_kv.stat_slab_h2d_bytes : 0ull;
                int cur = 0;
                auto run_chunked_prefill = [&](const std::vector<int>& toks, bool append_mode,
                                               size_t auto_ckpt_off = 0, bool auto_ckpt_pin = false) -> int {
                    const size_t n_new = toks.size();
                    const size_t total_n = prompt.size();
                    const bool allow_lm = (eng.num_slots == 1 && eng.pending_img_spans.empty() && cfg.layer_major_rows > cfg.max_batch_rows);
                    const size_t step_sz = static_cast<size_t>(std::max(1, allow_lm ? cfg.layer_major_rows : cfg.max_batch_rows));
                    fprintf(stdout, "PREFILL_PROG %zu %zu %zu %s 0.0 -1\n", cached_n, total_n, cached_n, cache_src);
                    fflush(stdout);
                    int next_tok = 0;
                    bool auto_ckpt_done = false;
                    const bool mtp_ring_capped = eng.shadow_kv_active || (target_bank == 1);
                    for (size_t off = 0; off < n_new; ) {
                        const size_t rem_cur = n_new - off;
                        size_t chunk_len = std::min(step_sz, rem_cur);
                        bool hit_auto_ckpt = false;
                        if (auto_ckpt_off > 0 && !auto_ckpt_done && off < auto_ckpt_off) {
                            const size_t to_ckpt = auto_ckpt_off - off;
                            if (chunk_len >= to_ckpt) {
                                chunk_len = to_ckpt;
                                hit_auto_ckpt = true;
                            }
                        }
                        if (allow_lm && eng.cfg.enable_mtp && mtp_ring_capped && !hit_auto_ckpt) {
                            const size_t rem_ref = (auto_ckpt_off > 0 && !auto_ckpt_done && off < auto_ckpt_off)
                                ? (auto_ckpt_off - off) : rem_cur;
                            const size_t mtp_win = static_cast<size_t>(kMtpShadowGlobalWin);
                            if (rem_ref <= mtp_win) {
                                chunk_len = std::min(chunk_len, static_cast<size_t>(cfg.max_batch_rows));
                            } else if (rem_ref - chunk_len < mtp_win) {
                                chunk_len = rem_ref - mtp_win;
                            }
                        }
                        bool is_last = (off + chunk_len == n_new);
                        size_t rem_after = n_new - (off + chunk_len);
                        bool skip_mtp = false;
                        if (auto_ckpt_off > 0 && !auto_ckpt_done) {
                            const size_t rem_after_ckpt = auto_ckpt_off - (off + chunk_len);
                            skip_mtp = mtp_ring_capped && (rem_after_ckpt >= static_cast<size_t>(kMtpShadowGlobalWin));
                        } else {
                            skip_mtp = mtp_ring_capped && (rem_after >= static_cast<size_t>(kMtpShadowGlobalWin));
                        }
                        std::vector<int> chunk_vec(toks.begin() + off, toks.begin() + off + chunk_len);
                        const size_t l47_rem_ref = (auto_ckpt_off > 0 && !auto_ckpt_done)
                            ? (auto_ckpt_off - (off + chunk_len)) : rem_after;
                        const size_t l47_guard = (eng.cfg.enable_mtp && mtp_ring_capped) ? static_cast<size_t>(kMtpShadowGlobalWin + 4) : 4ul;
                        const bool skip_l47 = !is_last && (l47_rem_ref >= l47_guard) && (!eng.cfg.enable_mtp || skip_mtp);
                        next_tok = eng.prefill_continue(chunk_vec, (is_last && need_logits) ? logits.data() : nullptr, skip_mtp, skip_l47);
                        const bool append_this = append_mode || (off > 0);
                        active_cache.on_prefill_slot(0, append_this, chunk_vec, eng.slot_pos[0], &req_img_metas);
                        if (hit_auto_ckpt) {
                            auto_ckpt_done = true;
                            const size_t expected_pos = cached_n + auto_ckpt_off;
                            if (eng.num_slots == 1 && active_cache.tokens[0].size() == expected_pos) {
                                eng.save_prompt_checkpoint(
                                    active_cache.tokens[0], active_cache.img_spans[0], auto_ckpt_pin);
                            }
                        }
                        double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                        size_t done_new = off + chunk_len;
                        size_t done_total = cached_n + done_new;
                        double tps = (el_s > 1e-4) ? (static_cast<double>(done_new) / el_s) : 0.0;
                        size_t rem = (total_n > done_total) ? (total_n - done_total) : 0ul;
                        long long eta_ms = (rem == 0) ? 0ll
                            : ((tps > 1.0) ? static_cast<long long>((static_cast<double>(rem) / tps) * 1000.0) : -1ll);
                        fprintf(stdout, "PREFILL_PROG %zu %zu %zu %s %.1f %lld\n",
                                done_total, total_n, cached_n, cache_src, tps, eta_ms);
                        fflush(stdout);
                        off += chunk_len;
                    }
                    if (!req_img_metas.empty() && active_cache.tokens[0].size() == total_n) {
                        active_cache.img_spans[0] = req_img_metas;
                    }
                    return next_tok;
                };

                uint64_t skv_hits0 = 0, skv_misses0 = 0, skv_ovf0 = 0, skv_h2d0 = 0;
                auto snap_skv_req0 = [&]() {
                    if (eng.shadow_kv_active) {
                        eng.shadow_kv.sync_stats(eng.compute_stream);
                        skv_hits0 = eng.shadow_kv.stat_hits;
                        skv_misses0 = eng.shadow_kv.stat_misses;
                        skv_ovf0 = eng.shadow_kv.stat_overflow_pages;
                        skv_h2d0 = eng.shadow_kv.stat_h2d_bytes;
                    }
                };

                {
                    struct PendingImgGuard {
                        InklingEngine& e;
                        ~PendingImgGuard() { e.clear_pending_img_spans(); }
                    } img_guard{eng};
                    if (!req_img_spans.empty()) {
                        eng.set_pending_img_spans(std::move(req_img_spans), 0);
                    }
                    const size_t pre_img_pos = (eng.num_slots == 1 && !req_img_metas.empty())
                        ? find_pre_image_ckpt_pos(prompt, req_img_metas, kTokUserMsg, kTokContentImage)
                        : 0ul;
                    size_t pre_img_off = 0;
                    if (pre_img_pos >= 256 && pre_img_pos < prompt.size() && pre_img_pos > cached_n) {
                        pre_img_off = pre_img_pos - cached_n;
                    }
                    if (live_hit) {
                        eng.ensure_kv_capacity(static_cast<int>(prompt.size()) + 4);
                        if (pm.slot != 0) {
                            eng.fork_slot(pm.slot, 0);
                            INKD_CUDA_CHECK(cudaStreamSynchronize(eng.compute_stream));
                            active_cache.on_fork_slot(pm.slot, 0, eng.slot_pos[pm.slot], eng.slot_pos[0]);
                        }
                        if (pre_img_pos >= 256 && pre_img_pos == cached_n &&
                            active_cache.tokens[0].size() == pre_img_pos &&
                            eng.slot_pos[0] == static_cast<int>(pre_img_pos)) {
                            eng.save_prompt_checkpoint(
                                active_cache.tokens[0], active_cache.img_spans[0], /*pin_boundary=*/true);
                        }
                        snap_skv_req0();
                        std::vector<int> suffix(prompt.begin() + cached_n, prompt.end());
                        cur = run_chunked_prefill(suffix, /*append_mode=*/true, pre_img_off, pre_img_off > 0);
                    } else if (ckpt_hit) {
                        eng.restore_prompt_checkpoint(ckpt_idx);
                        active_cache.tokens[0] = eng.prompt_ckpts[ckpt_idx].tokens;
                        active_cache.img_spans[0] = eng.prompt_ckpts[ckpt_idx].img_spans;
                        active_cache.touch(0);
                        eng.ensure_kv_capacity(static_cast<int>(prompt.size()) + 4);
                        if (pre_img_pos >= 256 && pre_img_pos == cached_n &&
                            active_cache.tokens[0].size() == pre_img_pos &&
                            eng.slot_pos[0] == static_cast<int>(pre_img_pos)) {
                            eng.save_prompt_checkpoint(
                                active_cache.tokens[0], active_cache.img_spans[0], /*pin_boundary=*/true);
                        }
                        snap_skv_req0();
                        std::vector<int> suffix(prompt.begin() + cached_n, prompt.end());
                        cur = run_chunked_prefill(suffix, /*append_mode=*/true, pre_img_off, pre_img_off > 0);
                    } else {
                        if (target_bank == 0 && eng.num_slots == 1 && eng.global_ring > eng.kv_init_ring &&
                            static_cast<int>(prompt.size()) + 4096 < eng.kv_init_ring) {
                            eng.maybe_shrink_kv_to_init();
                            active_cache.reset_all();
                        } else {
                            eng.clear_prompt_checkpoints();
                            eng.reset_slot(0);
                            active_cache.reset_slot(0);
                        }
                        eng.ensure_kv_capacity(static_cast<int>(prompt.size()) + 4);
                        snap_skv_req0();
                        if (target_bank == 1 && eng.num_slots == 1 && lcp_live >= 2048 &&
                            lcp_live < prompt.size() && req_img_metas.empty()) {
                            // Auto-checkpoint Bank-1 shared prefix (e.g. recurring side-call system prompt) so
                            // subsequent side-calls hit `[ckpt]` in ~2ms instead of re-prefilling from 0!
                            std::vector<int> shared_pfx(prompt.begin(), prompt.begin() + lcp_live);
                            std::vector<int> shared_suf(prompt.begin() + lcp_live, prompt.end());
                            eng.prefill_continue(shared_pfx, nullptr);
                            active_cache.on_prefill_slot(0, /*append_mode=*/false, shared_pfx, eng.slot_pos[0], &req_img_metas);
                            eng.save_prompt_checkpoint(shared_pfx, {});
                            cur = run_chunked_prefill(shared_suf, /*append_mode=*/true);
                        } else {
                            cur = run_chunked_prefill(prompt, /*append_mode=*/false, pre_img_off, pre_img_off > 0);
                        }
                    }
                }
                const uint64_t pf_exp_h2d = eng.expert_store.stat_h2d_bytes - pf_exp_h2d0;
                const uint64_t pf_slab_h2d = eng.shadow_kv_active ? (eng.shadow_kv.stat_slab_h2d_bytes - pf_slab_h2d0) : 0ull;
                if (need_logits) {
                    cur = sample_top_p(logits, temp, top_p, rng);
                }
                double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
                fprintf(stdout, "PREFILL %zu %zu %.2f\n", prompt.size(), cached_n, pf_ms);
                fflush(stdout);

                std::vector<int> emitted;
                emitted.reserve(std::min(max_tokens, 32768));
                emitted.push_back(cur);
                if (rl_mode) {
                    const float lp0 = calc_logprob_at_temp(logits, cur, temp);
                    if (eng.loop_b5.active) {
                        fprintf(stdout, "TOK_TEL %d|%.6f|%.6f|%u\n",
                                cur, lp0, eng.slot_last_p_loop[0], static_cast<unsigned>(eng.slot_last_loop_action[0]));
                    } else {
                        fprintf(stdout, "TOK_TEL %d|%.6f||\n", cur, lp0);
                    }
                } else {
                    fprintf(stdout, "TOK %d\n", cur);
                }
                fflush(stdout);

                // Post-TOK-0 housekeeping (runs AFTER first token is flushed to client, BEFORE decode step 1 mutates KV/conv):
                // Snapshot prompt-end state right before decoding `<think>...` so subsequent turns with
                // stripped reasoning traces restore in ~4 ms (0 VRAM, 100% bit-exact)!
                if (eng.num_slots == 1 && prompt.size() >= 256 && active_cache.tokens[0].size() == prompt.size()) {
                    const bool post_pin_ckpt = (pin_ckpt_i != 0) && req_img_metas.empty();
                    eng.save_prompt_checkpoint(active_cache.tokens[0], active_cache.img_spans[0], post_pin_ckpt);
                }
                eng.loop_b5.release_p1_host_slab(eng.compute_stream);
                uint64_t skv_dec_hits0 = 0, skv_dec_misses0 = 0;
                if (eng.shadow_kv_active) {
                    eng.shadow_kv.sync_stats(eng.compute_stream);
                    skv_dec_hits0 = eng.shadow_kv.stat_hits;
                    skv_dec_misses0 = eng.shadow_kv.stat_misses;
                }
                if (cfg.enable_mtp && cfg.suffix_draft) {
                    eng.suffix_index.sync(active_cache.tokens[0]);
                }

                auto t_dec0 = std::chrono::steady_clock::now();
                const uint64_t g_hits0 = eng.expert_store.stat_vram_hits;
                const uint64_t g_misses0 = eng.expert_store.stat_ram_misses;
                const uint64_t g_h2d0 = eng.expert_store.stat_h2d_bytes;
                const uint64_t g_swaps0 = eng.expert_store.stat_swaps;
                const uint64_t g_la_pf0 = eng.expert_store.stat_la_prefetched;
                const uint64_t g_la_ht0 = eng.expert_store.stat_la_hits;
                const SpecStats spec0 = eng.spec_stats;
                std::string finish_reason = "length";
                std::string log_reason;
                int mtp_steps = 0;
                int break_steps_left = 0;

                // Inkling-2 special control token IDs (verified against tokenizer.json)
                constexpr int kTokModelMsg        = 200001; // <|message_model|>
                constexpr int kTokContentText     = 200004; // <|content_text|>
                constexpr int kTokContentThink    = 200008; // <|content_thinking|>
                constexpr int kTokEndMsg          = 200010; // <|end_message|>
                constexpr int kTokContentToolJson = 200049; // <|content_invoke_tool_json|>
                constexpr int kTokContentToolText = 200057; // <|content_invoke_tool_text|>

                bool in_thinking = (!prompt.empty() && prompt.back() == kTokContentThink);
                bool in_tool_call = (!prompt.empty() && (prompt.back() == kTokContentToolJson || prompt.back() == kTokContentToolText));
                size_t rep_scan_start = 0;
                size_t ngram_scan_start = 0;
                auto track_block_tok = [&](int tid, size_t next_idx) {
                    if (tid == kTokContentThink) {
                        in_thinking = true;
                        in_tool_call = false;
                        ngram_scan_start = next_idx;
                    } else if (tid == kTokContentToolJson || tid == kTokContentToolText) {
                        in_thinking = false;
                        in_tool_call = true;
                        ngram_scan_start = next_idx;
                    } else if (tid == kTokContentText) {
                        in_thinking = false;
                        in_tool_call = false;
                        ngram_scan_start = next_idx;
                    } else if (tid == kTokEndMsg) {
                        in_thinking = false;
                        in_tool_call = false;
                        ngram_scan_start = next_idx;
                    }
                };
                track_block_tok(cur, emitted.size());
                bool forced_think_exit = false;
                bool forbid_think_next = false;

                // Returns true if generation should stop immediately (rep_loop).
                auto check_and_handle_repeat_loop = [&]() -> bool {
                    const RepeatLoopHit rep = detect_repeat_loop(emitted, rep_scan_start, ngram_scan_start, in_tool_call);
                    if (!rep.found) return false;
                    const char* kind = rep.ngram ? "ngram" : "cycle";
                    if (!rl_mode && in_thinking && !forced_think_exit &&
                        eng.cur_pos + 6 < 1048576 &&
                        static_cast<int>(emitted.size()) + 4 < max_tokens) {
                        fprintf(stderr,
                                "[inkd-worker] Exact repetition loop inside thinking (%s P=%zu reps=%zu at gen=%zu) -> exiting thinking (allowing tool or text)\n",
                                kind, rep.period, rep.reps, emitted.size());
                        eng.ensure_kv_capacity(eng.cur_pos + 6);
                        // Commit pending `cur` and <|end_message|> into KV cache + active_cache bit-exactly,
                        // leaving <|message_model|> as pending `cur` so the next step chooses naturally between
                        // <|content_invoke_tool_json|> or <|content_text|> (with <|content_thinking|> masked).
                        eng.decode_step(cur, nullptr);
                        active_cache.on_step_slot(0, cur, eng.cur_pos);
                        eng.decode_step(kTokEndMsg, nullptr);
                        active_cache.on_step_slot(0, kTokEndMsg, eng.cur_pos);
                        emitted.push_back(kTokEndMsg);
                        emitted.push_back(kTokModelMsg);
                        cur = kTokModelMsg;
                        fprintf(stdout, "TOK %d,%d\n", kTokEndMsg, kTokModelMsg);
                        fflush(stdout);
                        in_thinking = false;
                        in_tool_call = false;
                        forced_think_exit = true;
                        forbid_think_next = true;
                        rep_scan_start = emitted.size();
                        ngram_scan_start = emitted.size();
                        break_steps_left = 4;
                        return false;
                    }
                    fprintf(stderr,
                            "[inkd-worker] Exact repetition loop detected (%s P=%zu reps=%zu at gen=%zu, in_think=%d, in_tool=%d) -> stopping cleanly\n",
                            kind, rep.period, rep.reps, emitted.size(), in_thinking ? 1 : 0, in_tool_call ? 1 : 0);
                    finish_reason = "stop";
                    log_reason = "rep_loop";
                    return true;
                };

                if (cur == eos_id) {
                    finish_reason = "stop";
                } else {
                    while (static_cast<int>(emitted.size()) < max_tokens) {
                        const int step_need = eng.cur_pos + (use_mtp_now ? (mtp_depth + 2) : 2);
                        if (step_need >= 1048576) {
                            finish_reason = "length";
                            break;
                        }
                        eng.ensure_kv_capacity(step_need);
                        if (use_mtp_now && break_steps_left == 0) {
                            int rem = max_tokens - static_cast<int>(emitted.size());
                            int pos_before = eng.cur_pos;
                            auto acc = use_mtp_sampled
                                ? eng.decode_step_mtp_sampled(cur, mtp_depth, temp, top_p, rng, eos_id, rem)
                                : eng.decode_step_mtp(cur, mtp_depth, eos_id, rem);
                            mtp_steps++;
                            active_cache.on_mtp_step(0, cur, acc, pos_before, eng.cur_pos);
                            bool hit_eos = false;
                            size_t emit_n = 0;
                            for (size_t k = 0; k < acc.size(); ++k) {
                                emitted.push_back(acc[k]);
                                track_block_tok(acc[k], emitted.size());
                                cur = acc[k];
                                emit_n = k + 1;
                                if (acc[k] == eos_id) {
                                    hit_eos = true;
                                    break;
                                }
                            }
                            if (rl_mode) {
                                fprintf(stdout, "TOK_TEL ");
                                for (size_t k = 0; k < emit_n; ++k) {
                                    if (k > 0) fputc(',', stdout);
                                    fprintf(stdout, "%d", acc[k]);
                                }
                                fputc('|', stdout);
                                for (size_t k = 0; k < emit_n && k < eng.last_step_logprobs.size(); ++k) {
                                    if (k > 0) fputc(',', stdout);
                                    fprintf(stdout, "%.6f", eng.last_step_logprobs[k]);
                                }
                                fputc('|', stdout);
                                if (eng.loop_b5.active) {
                                    for (size_t k = 0; k < emit_n && k < eng.last_step_p_loops.size(); ++k) {
                                        if (k > 0) fputc(',', stdout);
                                        fprintf(stdout, "%.6f", eng.last_step_p_loops[k]);
                                    }
                                    fputc('|', stdout);
                                    for (size_t k = 0; k < emit_n && k < eng.last_step_loop_actions.size(); ++k) {
                                        if (k > 0) fputc(',', stdout);
                                        fprintf(stdout, "%u", static_cast<unsigned>(eng.last_step_loop_actions[k]));
                                    }
                                } else {
                                    fputc('|', stdout);
                                }
                                fputc('\n', stdout);
                            } else {
                                fprintf(stdout, "TOK ");
                                for (size_t k = 0; k < emit_n; ++k) {
                                    if (k > 0) fputc(',', stdout);
                                    fprintf(stdout, "%d", acc[k]);
                                }
                                fputc('\n', stdout);
                            }
                            fflush(stdout);
                            if (hit_eos) {
                                finish_reason = "stop";
                                break;
                            }
                            if (check_and_handle_repeat_loop()) break;
                        } else {
                            bool sample_step = (break_steps_left > 0) || (temp > 1e-5f);
                            float st_temp = (break_steps_left > 0) ? std::max(1.0f, temp) : temp;
                            float st_topp = (break_steps_left > 0) ? 0.95f : top_p;
                            if (break_steps_left == 0 && cfg.enable_mtp && cfg.suffix_draft &&
                                eng.cur_pos + std::min(mtp_depth, 6) + 2 < 1048576) {
                                eng.ensure_kv_capacity(eng.cur_pos + std::min(mtp_depth, 6) + 2);
                                int rem = max_tokens - static_cast<int>(emitted.size());
                                int pos_before = eng.cur_pos;
                                auto acc = eng.decode_step_suffix_sampled(
                                    cur, std::min(mtp_depth, 6), st_temp, st_topp, rng, eos_id, rem);
                                if (!acc.empty()) {
                                    mtp_steps++;
                                    active_cache.on_mtp_step(0, cur, acc, pos_before, eng.cur_pos);
                                    bool hit_eos = false;
                                    size_t emit_n = 0;
                                    for (size_t k = 0; k < acc.size(); ++k) {
                                        emitted.push_back(acc[k]);
                                        track_block_tok(acc[k], emitted.size());
                                        cur = acc[k];
                                        emit_n = k + 1;
                                        if (acc[k] == eos_id) {
                                            hit_eos = true;
                                            break;
                                        }
                                    }
                                    if (rl_mode) {
                                        fprintf(stdout, "TOK_TEL ");
                                        for (size_t k = 0; k < emit_n; ++k) {
                                            if (k > 0) fputc(',', stdout);
                                            fprintf(stdout, "%d", acc[k]);
                                        }
                                        fputc('|', stdout);
                                        for (size_t k = 0; k < emit_n && k < eng.last_step_logprobs.size(); ++k) {
                                            if (k > 0) fputc(',', stdout);
                                            fprintf(stdout, "%.6f", eng.last_step_logprobs[k]);
                                        }
                                        fputc('|', stdout);
                                        if (eng.loop_b5.active) {
                                            for (size_t k = 0; k < emit_n && k < eng.last_step_p_loops.size(); ++k) {
                                                if (k > 0) fputc(',', stdout);
                                                fprintf(stdout, "%.6f", eng.last_step_p_loops[k]);
                                            }
                                            fputc('|', stdout);
                                            for (size_t k = 0; k < emit_n && k < eng.last_step_loop_actions.size(); ++k) {
                                                if (k > 0) fputc(',', stdout);
                                                fprintf(stdout, "%u", static_cast<unsigned>(eng.last_step_loop_actions[k]));
                                            }
                                        } else {
                                            fputc('|', stdout);
                                        }
                                        fputc('\n', stdout);
                                    } else {
                                        fprintf(stdout, "TOK ");
                                        for (size_t k = 0; k < emit_n; ++k) {
                                            if (k > 0) fputc(',', stdout);
                                            fprintf(stdout, "%d", acc[k]);
                                        }
                                        fputc('\n', stdout);
                                    }
                                    fflush(stdout);
                                    if (hit_eos) {
                                        finish_reason = "stop";
                                        break;
                                    }
                                    if (check_and_handle_repeat_loop()) break;
                                    continue;
                                }
                            }
                            if (break_steps_left > 0) break_steps_left--;
                            int nxt = eng.decode_step(cur, (sample_step || rl_mode) ? logits.data() : nullptr, rng());
                            active_cache.on_step_slot(0, cur, eng.cur_pos);
                            if (forbid_think_next) {
                                forbid_think_next = false;
                                if (static_cast<size_t>(kTokContentThink) < logits.size()) logits[kTokContentThink] = -1e30f;
                                if (static_cast<size_t>(eos_id) < logits.size()) logits[eos_id] = -1e30f;
                                if (static_cast<size_t>(kTokEndMsg) < logits.size()) logits[kTokEndMsg] = -1e30f;
                                if (static_cast<size_t>(kTokModelMsg) < logits.size()) logits[kTokModelMsg] = -1e30f;
                            }
                            if (sample_step) nxt = sample_top_p(logits, st_temp, st_topp, rng);
                            emitted.push_back(nxt);
                            track_block_tok(nxt, emitted.size());
                            cur = nxt;
                            if (rl_mode) {
                                const float lp_nxt = calc_logprob_at_temp(logits, nxt, st_temp);
                                if (eng.loop_b5.active) {
                                    fprintf(stdout, "TOK_TEL %d|%.6f|%.6f|%u\n",
                                            nxt, lp_nxt, eng.slot_last_p_loop[0], static_cast<unsigned>(eng.slot_last_loop_action[0]));
                                } else {
                                    fprintf(stdout, "TOK_TEL %d|%.6f||\n", nxt, lp_nxt);
                                }
                            } else {
                                fprintf(stdout, "TOK %d\n", nxt);
                            }
                            fflush(stdout);
                            if (nxt == eos_id) {
                                finish_reason = "stop";
                                break;
                            }
                            if (check_and_handle_repeat_loop()) break;
                        }
                    }
                }
                const char* shown_reason = log_reason.empty() ? finish_reason.c_str() : log_reason.c_str();
                double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                const uint64_t d_copy_steps = eng.spec_stats.copy_steps - spec0.copy_steps;
                const uint64_t d_copy_drafted = eng.spec_stats.copy_drafted - spec0.copy_drafted;
                const uint64_t d_copy_accepted = eng.spec_stats.copy_accepted - spec0.copy_accepted;
                const uint64_t d_h1_cuts = eng.spec_stats.h1_cuts - spec0.h1_cuts;
                const uint64_t d_h1_saved = eng.spec_stats.h1_rows_saved - spec0.h1_rows_saved;
                fprintf(stdout, "DONE %s %zu %.2f %d\n", finish_reason.c_str(), emitted.size(), dec_ms, mtp_steps);
                fflush(stdout);
                if (cache_hit) {
                    fprintf(stderr,
                            "[inkd-worker] req done [b%d]: prompt=%zu (hit=%zu [%s], %.1fms) | gen=%zu tok in %.2fs (%.1f tok/s, mtp_steps=%d, reason=%s)"
                            " | copy=%llu(%llu/%llu) h1_cuts=%llu(saved=%llu)",
                            target_bank,
                            prompt.size(), cached_n, cache_src, pf_ms,
                            emitted.size(), dec_ms / 1000.0,
                            emitted.size() / std::max(dec_ms / 1000.0, 1e-6),
                            mtp_steps, shown_reason,
                            static_cast<unsigned long long>(d_copy_steps),
                            static_cast<unsigned long long>(d_copy_accepted),
                            static_cast<unsigned long long>(d_copy_drafted),
                            static_cast<unsigned long long>(d_h1_cuts),
                            static_cast<unsigned long long>(d_h1_saved));
                } else {
                    fprintf(stderr,
                            "[inkd-worker] req done [b%d]: prompt=%zu (hit=0 lcp=%zu/%zu, %.1fms) | gen=%zu tok in %.2fs (%.1f tok/s, mtp_steps=%d, reason=%s)"
                            " | copy=%llu(%llu/%llu) h1_cuts=%llu(saved=%llu)",
                            target_bank,
                            prompt.size(), lcp_live, live_len, pf_ms,
                            emitted.size(), dec_ms / 1000.0,
                            emitted.size() / std::max(dec_ms / 1000.0, 1e-6),
                            mtp_steps, shown_reason,
                            static_cast<unsigned long long>(d_copy_steps),
                            static_cast<unsigned long long>(d_copy_accepted),
                            static_cast<unsigned long long>(d_copy_drafted),
                            static_cast<unsigned long long>(d_h1_cuts),
                            static_cast<unsigned long long>(d_h1_saved));
                }
                if (eng.shadow_kv_active) {
                    eng.shadow_kv.sync_stats(eng.compute_stream);
                    const uint64_t dh   = (eng.shadow_kv.stat_hits >= skv_hits0) ? (eng.shadow_kv.stat_hits - skv_hits0) : eng.shadow_kv.stat_hits;
                    const uint64_t dm   = (eng.shadow_kv.stat_misses >= skv_misses0) ? (eng.shadow_kv.stat_misses - skv_misses0) : eng.shadow_kv.stat_misses;
                    const uint64_t dov  = (eng.shadow_kv.stat_overflow_pages >= skv_ovf0) ? (eng.shadow_kv.stat_overflow_pages - skv_ovf0) : eng.shadow_kv.stat_overflow_pages;
                    const uint64_t dh2d = (eng.shadow_kv.stat_h2d_bytes >= skv_h2d0) ? (eng.shadow_kv.stat_h2d_bytes - skv_h2d0) : eng.shadow_kv.stat_h2d_bytes;
                    const uint64_t dech = (eng.shadow_kv.stat_hits >= skv_dec_hits0) ? (eng.shadow_kv.stat_hits - skv_dec_hits0) : 0ull;
                    const uint64_t decm = (eng.shadow_kv.stat_misses >= skv_dec_misses0) ? (eng.shadow_kv.stat_misses - skv_dec_misses0) : 0ull;
                    const double hit_pct = (dh + dm > 0) ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm)) : 100.0;
                    const double dec_hit_pct = (dech + decm > 0) ? (100.0 * static_cast<double>(dech) / static_cast<double>(dech + decm)) : 100.0;
                    fprintf(stderr, " | skv_hit=%.1f%%(dec=%.1f%%) miss=%llu ovf=%llu h2d=%.1fMB",
                            hit_pct, dec_hit_pct,
                            static_cast<unsigned long long>(dm),
                            static_cast<unsigned long long>(dov),
                            static_cast<double>(dh2d) / double(1ull << 20));
                }
                const uint64_t gd_hits = eng.expert_store.stat_vram_hits - g_hits0;
                const uint64_t gd_misses = eng.expert_store.stat_ram_misses - g_misses0;
                const uint64_t gd_h2d = eng.expert_store.stat_h2d_bytes - g_h2d0;
                const uint64_t gd_swaps = eng.expert_store.stat_swaps - g_swaps0;
                const uint64_t gd_tot = gd_hits + gd_misses;
                if (gd_tot > 0) {
                    const double vh = 100.0 * static_cast<double>(gd_hits) / static_cast<double>(gd_tot);
                    fprintf(stderr, " | vram_hit=%.1f%% h2d=%.1fGB swaps=%llu pf_h2d=%.1fGB pf_slab=%.1fGB",
                            vh, static_cast<double>(gd_h2d) / 1e9,
                            static_cast<unsigned long long>(gd_swaps),
                            static_cast<double>(pf_exp_h2d) / 1e9,
                            static_cast<double>(pf_slab_h2d) / 1e9);
                } else if (pf_exp_h2d > 0 || pf_slab_h2d > 0) {
                    fprintf(stderr, " | pf_h2d=%.1fGB pf_slab=%.1fGB",
                            static_cast<double>(pf_exp_h2d) / 1e9,
                            static_cast<double>(pf_slab_h2d) / 1e9);
                }
                const uint64_t gd_la_pf = eng.expert_store.stat_la_prefetched - g_la_pf0;
                const uint64_t gd_la_ht = eng.expert_store.stat_la_hits - g_la_ht0;
                if (eng.cfg.lookahead_max > 0 || gd_la_pf > 0) {
                    const double la_hit_pct = (gd_la_pf > 0) ? (100.0 * static_cast<double>(gd_la_ht) / static_cast<double>(gd_la_pf)) : 0.0;
                    const double la_rec_pct = (gd_misses > 0) ? (100.0 * static_cast<double>(gd_la_ht) / static_cast<double>(gd_misses)) : 0.0;
                    fprintf(stderr, " | la_hit=%.1f%% (%llu/%llu) la_rec=%.1f%%",
                            la_hit_pct, static_cast<unsigned long long>(gd_la_ht),
                            static_cast<unsigned long long>(gd_la_pf), la_rec_pct);
                }
                fprintf(stderr, "\n");
                // Idle-gated Bank-0 KV auto-persist: mark pending here so back-to-back queued requests
                // experience 0 ms NVMe stall; flushes cleanly after 2.0s of stdin idleness (or on QUIT)!
                if (!kv_cache_file.empty() && target_bank == 0 && eng.num_slots == 1 && eng.shadow_kv_active) {
                    const size_t new_pf_toks = (prompt.size() > cached_n) ? (prompt.size() - cached_n) : 0ul;
                    const int cur_b0_pos = eng.slot_pos[0];
                    const bool big_prefill = (new_pf_toks >= 16384);
                    const bool big_growth = (cur_b0_pos >= 16384 && (cur_b0_pos - last_saved_bank0_pos) >= 32768);
                    if (big_prefill || big_growth) {
                        bank0_kv_save_pending = true;
                    }
                }
                }
            gen_next_cmd:;
            } catch (const std::exception& e) {
                staged_img_spans.clear();
                eng.clear_pending_img_spans();
                eng.reset_state();
                if (eng.active_kv_bank == 1) scratch_slot_cache.reset_all();
                else slot_cache.reset_all();
                fprintf(stdout, "ERR %s\n", e.what());
                fflush(stdout);
            }
        }
    }
    return 0;
}
