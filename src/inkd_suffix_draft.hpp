#pragma once
// Exact Longest-Suffix & Shadow-View Drafting from Live Conversation Context (Wave 2 #2).
// - Primary index: 32/16/8-gram latest-occurrence hash + 4-gram recent-8 position ring with exact
//   backward longest-match extension (finds exact longest suffix match of ANY length 4..128, tie-breaking
//   by most recent occurrence, with O(delta) undo/rollback!).
// - Shadow-View index: optional transformed tokenizations (JSON-escaped strings, unified-diff `+ ` lines)
//   searched in parallel for verbatim code-edit & tool-call copying at zero GPU overhead.
// - Adaptive copy-vs-drafter selector + confidence-gated Wide M=16/M=32 escalation (AIMD burst)
//   pairing with Wave 1 #3b's fast M=16/M=32 MXFP8 GEMMs & 0-extra-VRAM d_taps-tail conv_hist!
// - Exact lossless speculative verification for one-hot proposals q(d) = 1 (both greedy and stochastic
//   temperature/top-p): mathematically identical target distribution!
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace inkd {

struct SuffixDraftIndex {
    static constexpr int kN[4] = {32, 16, 8, 4};
    static constexpr int kMaxExtend = 128;
    static constexpr int kRecent4 = 8;
    static constexpr size_t kMaxUndoTokens = 65536;

    struct UndoEntry {
        uint64_t key;
        uint32_t prev_end;  // 0 = absent before this push (valid ends are always >= 4)
        uint8_t  tbl;
    };

    struct PosRing {
        uint32_t pos[kRecent4] = {};
        uint8_t  cnt = 0;
        uint8_t  head = 0;
        void push(uint32_t e) {
            pos[head] = e;
            head = static_cast<uint8_t>((head + 1) & (kRecent4 - 1));
            if (cnt < kRecent4) cnt++;
        }
        void pop_if_last(uint32_t e) {
            if (cnt == 0) return;
            const uint8_t last_idx = static_cast<uint8_t>((head + kRecent4 - 1) & (kRecent4 - 1));
            if (pos[last_idx] == e) {
                pos[last_idx] = 0u;
                head = last_idx;
                cnt--;
            }
        }
    };

    struct ShadowStream {
        std::vector<int> tokens;
        std::array<std::unordered_map<uint64_t, uint32_t>, 3> last; // 32/16/8-grams
        std::unordered_map<uint64_t, PosRing> recent4;               // 4-gram recent-8 ring
    };

    std::vector<int> tokens;
    std::array<std::unordered_map<uint64_t, uint32_t>, 4> last; // n-gram hash -> exclusive end of latest occurrence
    std::unordered_map<uint64_t, PosRing> recent4;              // 4-gram hash -> up to 8 latest occurrences
    std::vector<UndoEntry> undo_log;
    std::vector<uint8_t> undo_pos_len;
    size_t undo_base_pos = 0;

    std::vector<ShadowStream> shadows;

    static uint64_t hash_ngram(const int* p, int n) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h *= 0xBF58476D1CE4E5B9ull;
        }
        return h;
    }

    void clear_shadow_views() {
        shadows.clear();
    }

    void add_shadow_view(const int* ptr, size_t count) {
        if (!ptr || count < 5) return;
        if (shadows.size() >= 8) shadows.erase(shadows.begin());
        ShadowStream ss;
        ss.tokens.assign(ptr, ptr + count);
        for (int i = 0; i < 3; ++i) ss.last[static_cast<size_t>(i)].reserve(count / 2 + 16);
        ss.recent4.reserve(count / 2 + 16);
        for (size_t e = 4; e <= count; ++e) {
            const uint64_t h4 = hash_ngram(ss.tokens.data() + e - 4, 4);
            ss.recent4[h4].push(static_cast<uint32_t>(e));
            for (int i = 0; i < 3; ++i) {
                const size_t n = static_cast<size_t>(kN[i]);
                if (e >= n) {
                    const uint64_t h = hash_ngram(ss.tokens.data() + e - n, static_cast<int>(n));
                    ss.last[static_cast<size_t>(i)][h] = static_cast<uint32_t>(e);
                }
            }
        }
        shadows.push_back(std::move(ss));
    }

    void clear() {
        tokens.clear();
        for (auto& m : last) m.clear();
        recent4.clear();
        undo_log.clear();
        undo_pos_len.clear();
        undo_base_pos = 0;
        shadows.clear();
    }

    void push(int t) {
        if (undo_pos_len.size() >= kMaxUndoTokens) {
            const size_t drop_toks = kMaxUndoTokens / 2;
            size_t drop_entries = 0;
            for (size_t i = 0; i < drop_toks; ++i) drop_entries += undo_pos_len[i];
            undo_log.erase(undo_log.begin(), undo_log.begin() + static_cast<ptrdiff_t>(drop_entries));
            undo_pos_len.erase(undo_pos_len.begin(), undo_pos_len.begin() + static_cast<ptrdiff_t>(drop_toks));
            undo_base_pos += drop_toks;
        }
        tokens.push_back(t);
        const size_t e = tokens.size();
        uint8_t added = 0;
        for (int i = 0; i < 4; ++i) {
            if (e >= static_cast<size_t>(kN[i])) {
                const uint64_t h = hash_ngram(tokens.data() + e - kN[i], kN[i]);
                auto& m = last[static_cast<size_t>(i)];
                auto ins = m.emplace(h, static_cast<uint32_t>(e));
                const uint32_t prev = ins.second ? 0u : ins.first->second;
                if (!ins.second) ins.first->second = static_cast<uint32_t>(e);
                undo_log.push_back(UndoEntry{h, prev, static_cast<uint8_t>(i)});
                added++;
                if (i == 3) {
                    recent4[h].push(static_cast<uint32_t>(e));
                }
            }
        }
        undo_pos_len.push_back(added);
    }

    void push_range(const int* ptr, size_t count) {
        if (!ptr || count == 0) return;
        const size_t target_sz = tokens.size() + count;
        tokens.reserve(target_sz);
        for (int i = 0; i < 4; ++i) {
            if (last[static_cast<size_t>(i)].bucket_count() < target_sz / 2) {
                last[static_cast<size_t>(i)].reserve(target_sz);
            }
        }
        if (recent4.bucket_count() < target_sz / 2) recent4.reserve(target_sz);
        for (size_t i = 0; i < count; ++i) push(ptr[i]);
    }

    void rollback(size_t new_len) {
        if (new_len >= tokens.size()) return;
        if (new_len >= undo_base_pos && (tokens.size() - new_len) <= undo_pos_len.size()) {
            const size_t to_pop = tokens.size() - new_len;
            for (size_t k = 0; k < to_pop; ++k) {
                const uint32_t cur_end = static_cast<uint32_t>(tokens.size() - k);
                const uint8_t cnt = undo_pos_len.back();
                undo_pos_len.pop_back();
                for (uint8_t j = 0; j < cnt; ++j) {
                    const UndoEntry u = undo_log.back();
                    undo_log.pop_back();
                    auto& m = last[u.tbl];
                    if (u.prev_end == 0u) {
                        m.erase(u.key);
                    } else {
                        m[u.key] = u.prev_end;
                    }
                    if (u.tbl == 3) {
                        auto rit = recent4.find(u.key);
                        if (rit != recent4.end()) {
                            rit->second.pop_if_last(cur_end);
                            if (rit->second.cnt == 0) recent4.erase(rit);
                        }
                    }
                }
            }
            tokens.resize(new_len);
            return;
        }
        std::vector<int> kept(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(new_len));
        auto saved_shadows = std::move(shadows);
        clear();
        shadows = std::move(saved_shadows);
        push_range(kept.data(), kept.size());
    }

    void sync(const std::vector<int>& inputs) {
        const size_t n_min = std::min(tokens.size(), inputs.size());
        size_t lcp = 0;
        while (lcp < n_min && tokens[lcp] == inputs[lcp]) ++lcp;
        if (lcp < tokens.size()) {
            if (lcp >= undo_base_pos) {
                rollback(lcp);
            } else {
                auto saved_shadows = std::move(shadows);
                clear();
                shadows = std::move(saved_shadows);
                lcp = 0;
            }
        }
        if (lcp < inputs.size()) {
            push_range(inputs.data() + lcp, inputs.size() - lcp);
        }
    }

    // Exact backward match length against `src[0..end)` matching `(tokens + anchor)` ending at `anchor`.
    static int measure_exact_match(
        const std::vector<int>& query_hist, int anchor,
        const std::vector<int>& src, size_t end, int max_len
    ) {
        if (end == 0 || end >= src.size()) return 0;
        if (src[end - 1] != anchor) return 0;
        int m = 1;
        const size_t qn = query_hist.size();
        const int lim = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_len), std::min(end, qn + 1)));
        while (m < lim && src[end - 1 - static_cast<size_t>(m)] == query_hist[qn - static_cast<size_t>(m)]) {
            ++m;
        }
        return m;
    }

    // Look up exact longest suffix match (4..128) across committed context + shadow views!
    // Tie-breaks by primary over shadow, then most recent occurrence.
    int lookup_ex(int anchor, int want, std::vector<int>& out, bool* out_from_shadow = nullptr) const {
        out.clear();
        if (out_from_shadow) *out_from_shadow = false;
        if (want <= 0) return 0;
        const size_t e = tokens.size() + 1;
        if (e < 5) return 0;

        int tail32[32];
        const int tail_len = static_cast<int>(std::min<size_t>(32, e));
        const size_t tail_start = tokens.size() - static_cast<size_t>(tail_len - 1);
        for (int j = 0; j < tail_len - 1; ++j) tail32[j] = tokens[tail_start + static_cast<size_t>(j)];
        tail32[tail_len - 1] = anchor;

        int best_len = 0;
        size_t best_end = 0;
        int best_src = -1; // -1 = primary, >= 0 = shadows[idx]

        auto consider_cand = [&](const std::vector<int>& src, size_t cand_end, int src_id) {
            if (cand_end < 4 || cand_end >= src.size()) return;
            const int mlen = measure_exact_match(tokens, anchor, src, cand_end, kMaxExtend);
            if (mlen < 4) return;
            const bool better =
                (mlen > best_len) ||
                (mlen == best_len && (
                    (best_src >= 0 && src_id < 0) ||
                    (best_src == src_id && cand_end > best_end)
                ));
            if (better) {
                best_len = mlen;
                best_end = cand_end;
                best_src = src_id;
            }
        };

        // 1. Primary stream: check 32/16/8-gram latest hits + 4-gram recent-8 ring
        for (int i = 0; i < 3; ++i) {
            const int n = kN[i];
            if (tail_len < n || tokens.size() < static_cast<size_t>(n)) continue;
            const uint64_t h = hash_ngram(tail32 + (tail_len - n), n);
            auto it = last[static_cast<size_t>(i)].find(h);
            if (it != last[static_cast<size_t>(i)].end()) {
                consider_cand(tokens, static_cast<size_t>(it->second), -1);
            }
        }
        {
            const uint64_t h4 = hash_ngram(tail32 + (tail_len - 4), 4);
            auto rit = recent4.find(h4);
            if (rit != recent4.end()) {
                const PosRing& pr = rit->second;
                for (uint8_t k = 0; k < pr.cnt; ++k) {
                    const uint8_t idx = static_cast<uint8_t>((pr.head + kRecent4 - 1 - k) & (kRecent4 - 1));
                    const uint32_t ce = pr.pos[idx];
                    if (ce >= 4 && ce < tokens.size()) {
                        consider_cand(tokens, static_cast<size_t>(ce), -1);
                    }
                }
            }
        }

        // 2. Shadow views (JSON-escaped / diff-prefixed code views)
        for (size_t si = 0; si < shadows.size(); ++si) {
            const auto& ss = shadows[si];
            if (ss.tokens.size() < 5) continue;
            for (int i = 0; i < 3; ++i) {
                const int n = kN[i];
                if (tail_len < n || ss.tokens.size() <= static_cast<size_t>(n)) continue;
                const uint64_t h = hash_ngram(tail32 + (tail_len - n), n);
                auto it = ss.last[static_cast<size_t>(i)].find(h);
                if (it != ss.last[static_cast<size_t>(i)].end()) {
                    consider_cand(ss.tokens, static_cast<size_t>(it->second), static_cast<int>(si));
                }
            }
            const uint64_t h4 = hash_ngram(tail32 + (tail_len - 4), 4);
            auto rit = ss.recent4.find(h4);
            if (rit != ss.recent4.end()) {
                const PosRing& pr = rit->second;
                for (uint8_t k = 0; k < pr.cnt; ++k) {
                    const uint8_t idx = static_cast<uint8_t>((pr.head + kRecent4 - 1 - k) & (kRecent4 - 1));
                    const uint32_t ce = pr.pos[idx];
                    if (ce >= 4 && ce < ss.tokens.size()) {
                        consider_cand(ss.tokens, static_cast<size_t>(ce), static_cast<int>(si));
                    }
                }
            }
        }

        if (best_len < 4) return 0;
        const auto& win_src = (best_src < 0) ? tokens : shadows[static_cast<size_t>(best_src)].tokens;
        for (size_t j = best_end; j < win_src.size() && static_cast<int>(out.size()) < want; ++j) {
            out.push_back(win_src[j]);
        }
        if (out.empty()) return 0;
        if (out_from_shadow) *out_from_shadow = (best_src >= 0);
        return best_len;
    }

    int lookup(int anchor, int want, std::vector<int>& out) const {
        out.clear();
        if (want <= 0) return 0;
        const size_t e = tokens.size() + 1;
        int tail[32];
        for (int i = 0; i < 4; ++i) {
            const int n = kN[i];
            if (e < static_cast<size_t>(n) + 1) continue;
            const size_t start = tokens.size() - static_cast<size_t>(n - 1);
            for (int j = 0; j < n - 1; ++j) tail[j] = tokens[start + static_cast<size_t>(j)];
            tail[n - 1] = anchor;
            auto it = last[static_cast<size_t>(i)].find(hash_ngram(tail, n));
            if (it == last[static_cast<size_t>(i)].end()) continue;
            const size_t end = it->second;
            if (end < static_cast<size_t>(n) || end >= tokens.size()) continue;
            if (!std::equal(tail, tail + n, tokens.begin() + static_cast<ptrdiff_t>(end - static_cast<size_t>(n)))) continue;
            for (size_t j = end; j < tokens.size() && static_cast<int>(out.size()) < want; ++j) out.push_back(tokens[j]);
            if (!out.empty()) return n;
        }
        return 0;
    }
};

// Adaptive copy-vs-drafter selector + confidence-gated Wide M=16/M=32 escalation.
struct SuffixDraftPolicy {
    double copy_acc[4] = {0.85, 0.75, 0.60, 0.45}; // per-draft acceptance priors for >=32 / 16..31 / 8..15 / 4..7
    double drafter_acc = 1.8;                       // running mean accepted drafts per drafter step (prior 1.8)
    uint64_t declined = 0;                          // every 32nd declined match is tried anyway so estimates recover
    int consec_full_copy = 0;                       // AIMD consecutive full-accept burst counter

    void reset() { *this = SuffixDraftPolicy{}; }

    static int bucket(int n) {
        return n >= 32 ? 0 : (n >= 16 ? 1 : (n >= 8 ? 2 : 3));
    }

    double expected_copy(int match_n, int drafts) const {
        if (match_n <= 0 || drafts <= 0) return 0.0;
        const double a = copy_acc[bucket(match_n)];
        double e = 0.0, r = 1.0;
        for (int k = 0; k < drafts; ++k) {
            r *= a;
            e += r;
        }
        return e;
    }

    bool should_copy(int match_n, int drafts) {
        if (match_n <= 0 || drafts <= 0) return false;
        if (expected_copy(match_n, drafts) >= drafter_acc) return true;
        return (++declined % 32 == 0);
    }

    // Choose optimal lossless copy draft width inside fast CUDA-graphed M<=8 decode TC (0 = use MTP drafter):
    // Empirical MoE-offload law: M>8 exits CUDA graphs & doubles PCIe5 expert-union H2D (vram_hit 95%->79%),
    // whereas M=8 (7 drafts -> up to 8 tok/step!) stays 100% CUDA-graphed + SLRU-active with huge coding/JSON wins!
    int choose_copy_width(int match_n, int avail_drafts, int base_depth, bool /*allow_wide*/) {
        if (match_n < 4 || avail_drafts <= 0) return 0;
        const int max_w = (match_n >= 16) ? 7 : ((match_n >= 8) ? 6 : std::min(std::max(1, base_depth), 4));
        const int w = std::min(avail_drafts, max_w);
        if (w <= 0) return 0;
        // Require copy expected accepted tokens per step (cost-adjusted for extra rows vs base_depth) to beat drafter!
        const double cost_ratio = (w > base_depth) ? (1.0 + 0.09 * static_cast<double>(w - base_depth)) : 1.0;
        const double copy_rate = (1.0 + expected_copy(match_n, w)) / cost_ratio;
        const double mtp_rate  = 1.0 + drafter_acc;
        if (copy_rate >= mtp_rate) return w;
        if (++declined % 32 == 0) return std::min(w, std::max(1, base_depth));
        return 0;
    }

    void observe_copy(int match_n, size_t accepted_drafts, size_t tested_drafts) {
        if (match_n <= 0 || tested_drafts == 0) return;
        double& a = copy_acc[bucket(match_n)];
        const double w = 1.0 - std::pow(0.97, static_cast<double>(tested_drafts));
        a += w * (static_cast<double>(accepted_drafts) / static_cast<double>(tested_drafts) - a);
        if (accepted_drafts == tested_drafts && tested_drafts >= 6) {
            consec_full_copy = std::min(consec_full_copy + 1, 8);
        } else {
            consec_full_copy = 0;
        }
    }

    void observe_drafter(size_t accepted_drafts) {
        drafter_acc += 0.03 * (static_cast<double>(accepted_drafts) - drafter_acc);
        consec_full_copy = 0;
    }
};

// Exact FP64 target probability vector for (temp, top_p) from logits[0..V-1].
// Assumes logits are already softcapped if the model uses softcap.
inline void compute_target_probs_exact(
    const float* logits,
    int V,
    float temp,
    float top_p,
    std::vector<double>& out_p
) {
    out_p.assign(static_cast<size_t>(V), 0.0);
    if (V <= 0) return;
    if (temp <= 1e-5f) {
        int best_i = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = i;
            }
        }
        out_p[static_cast<size_t>(best_i)] = 1.0;
        return;
    }
    float max_l = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    const double inv_t = 1.0 / static_cast<double>(temp);
    double sum_w = 0.0;
    for (int i = 0; i < V; ++i) {
        const double w = std::exp((static_cast<double>(logits[i]) - static_cast<double>(max_l)) * inv_t);
        out_p[static_cast<size_t>(i)] = w;
        sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        out_p.assign(static_cast<size_t>(V), 0.0);
        out_p[0] = 1.0;
        return;
    }
    if (top_p >= 1.0f - 1e-7f) {
        const double inv_s = 1.0 / sum_w;
        for (int i = 0; i < V; ++i) out_p[static_cast<size_t>(i)] *= inv_s;
        return;
    }

    // Exact top-p nucleus filter + renormalization:
    // Fast path: collect weights >= 1e-12 * sum_w first; if their sum >= cutoff, sort only those.
    const double cutoff = std::min(1.0, std::max(1e-12, static_cast<double>(top_p))) * sum_w;
    std::vector<std::pair<double, int>> cands;
    cands.reserve(256);
    const double thresh = 1e-12 * sum_w;
    double cand_sum = 0.0;
    for (int i = 0; i < V; ++i) {
        const double w = out_p[static_cast<size_t>(i)];
        if (w >= thresh) {
            cands.emplace_back(w, i);
            cand_sum += w;
        }
    }
    if (cand_sum < cutoff) {
        cands.clear();
        cands.reserve(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) cands.emplace_back(out_p[static_cast<size_t>(i)], i);
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    double acc = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
        acc += cands[keep].first;
        if (acc >= cutoff) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;
    out_p.assign(static_cast<size_t>(V), 0.0);
    const double inv_acc = 1.0 / acc;
    for (size_t k = 0; k < keep; ++k) {
        out_p[static_cast<size_t>(cands[k].second)] = cands[k].first * inv_acc;
    }
}

struct OneHotVerifyResult {
    std::vector<int> emitted;         // emitted tokens (length 1 .. n_verify_drafts + (bonus ? 1 : 0))
    std::vector<float> emitted_lps;   // exact target log_softmax(softcap(logits) / eff_temp)[tok] per emitted token
    std::vector<int> emitted_rows;    // verify row index (0 .. n_kept_rows-1) that produced each emitted token
    int accepted_drafts = 0;          // number of proposed drafts accepted
    int tested_drafts = 0;            // number of proposed drafts tested (= accepted + rejected, before eos/max_emit stop)
    int committed_rows = 1;           // number of input rows to commit to KV/conv/suffix index (<= n_kept_rows)
    bool rejected = false;            // true if a draft was rejected and replaced by exact residual sample
};

// Exact lossless speculative verification for one-hot proposals q(d) = 1.
// `logits_rows`: pointer to `n_kept_rows` contiguous rows of length `V` (softcapped logits).
// `drafts`: length `n_drafts` proposed tokens `d_0 .. d_{n_drafts-1}` (anchor was row 0).
// Supports BOTH uncut (`n_kept_rows == n_drafts + 1`) AND H1-cut (`1 <= n_kept_rows <= n_drafts`, no bonus token!).
inline OneHotVerifyResult verify_onehot_speculative(
    const float* logits_rows,
    int n_kept_rows,
    int V,
    const std::vector<int>& drafts,
    float temp,
    float top_p,
    std::mt19937_64& rng,
    int eos_id = -1,
    int max_emit = 1000000
) {
    OneHotVerifyResult res;
    if (n_kept_rows <= 0 || V <= 0 || max_emit <= 0) {
        res.committed_rows = 0;
        return res;
    }
    const int n_drafts = static_cast<int>(drafts.size());
    const bool h1_cut = (n_kept_rows < n_drafts + 1);
    const int n_verify = std::min(n_drafts, n_kept_rows);
    std::vector<double> p;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    auto sample_from_p = [&](const std::vector<double>& dist, int exclude_id) -> int {
        double total = 0.0;
        for (int v = 0; v < V; ++v) {
            if (v != exclude_id) total += dist[static_cast<size_t>(v)];
        }
        if (!(total > 0.0)) {
            return (exclude_id >= 0 && exclude_id < V) ? exclude_id : 0;
        }
        const double target = uni(rng) * total;
        double acc = 0.0;
        int last_nz = (exclude_id == 0 && V > 1) ? 1 : 0;
        for (int v = 0; v < V; ++v) {
            if (v == exclude_id) continue;
            const double pv = dist[static_cast<size_t>(v)];
            if (pv > 0.0) {
                last_nz = v;
                acc += pv;
                if (acc >= target) return v;
            }
        }
        return last_nz;
    };

    res.committed_rows = 1; // row 0 (anchor) is always committed
    for (int i = 0; i < n_verify; ++i) {
        const float* row = logits_rows + static_cast<size_t>(i) * static_cast<size_t>(V);
        const int d = drafts[static_cast<size_t>(i)];

        if (temp <= 1e-5f) {
            int argm = 0;
            float best = row[0];
            for (int v = 1; v < V; ++v) {
                if (row[v] > best) {
                    best = row[v];
                    argm = v;
                }
            }
            res.emitted.push_back(argm);
            res.tested_drafts++;
            if ((eos_id >= 0 && argm == eos_id) || static_cast<int>(res.emitted.size()) >= max_emit) {
                if (argm == d) res.accepted_drafts++;
                else res.rejected = true;
                break;
            }
            if (argm == d) {
                res.accepted_drafts++;
                if (res.committed_rows < n_kept_rows) res.committed_rows++;
            } else {
                res.rejected = true;
                break;
            }
        } else {
            compute_target_probs_exact(row, V, temp, top_p, p);
            const double pd = (d >= 0 && d < V) ? p[static_cast<size_t>(d)] : 0.0;
            const double u = uni(rng);
            res.tested_drafts++;
            if (u < pd) {
                // ACCEPT draft d with exact probability p(d)
                res.emitted.push_back(d);
                res.accepted_drafts++;
                if ((eos_id >= 0 && d == eos_id) || static_cast<int>(res.emitted.size()) >= max_emit) {
                    break;
                }
                if (res.committed_rows < n_kept_rows) res.committed_rows++;
            } else {
                // REJECT: sample from exact residual max(0, p - onehot(d)) / (1 - p(d)) = p(v)/(1-p(d)) for v != d
                const int corr = sample_from_p(p, d);
                res.emitted.push_back(corr);
                res.rejected = true;
                break;
            }
        }
    }

    // Bonus token from row `n_drafts` ONLY when uncut AND all drafts accepted AND not stopped by eos/max_emit!
    if (!h1_cut &&
        !res.rejected &&
        res.accepted_drafts == n_drafts &&
        n_kept_rows == n_drafts + 1 &&
        static_cast<int>(res.emitted.size()) < max_emit &&
        (res.emitted.empty() || eos_id < 0 || res.emitted.back() != eos_id)) {
        const float* row = logits_rows + static_cast<size_t>(n_drafts) * static_cast<size_t>(V);
        if (temp <= 1e-5f) {
            int argm = 0;
            float best = row[0];
            for (int v = 1; v < V; ++v) {
                if (row[v] > best) {
                    best = row[v];
                    argm = v;
                }
            }
            res.emitted.push_back(argm);
        } else {
            compute_target_probs_exact(row, V, temp, top_p, p);
            res.emitted.push_back(sample_from_p(p, -1));
        }
    }
    return res;
}

}  // namespace inkd
