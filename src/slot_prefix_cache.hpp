#pragma once
// Persistent per-slot KV + sconv prefix cache tracker with strict off-by-one invariants.
// Invariant for every slot s in [0, num_slots):
//   tokens[s] is either empty (untracked) OR tokens[s].size() == static_cast<size_t>(slot_pos[s]),
//   and tokens[s][0..slot_pos[s]-1] is the EXACT token sequence physically stepped into slot s's KV & sconv state.
// Note: tokens sampled as next-token output are NOT appended until actually stepped via prefill_slot / decode_step!
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "inkd_vision_spans.hpp"

namespace inkd {

struct SlotPrefixMatch {
    int slot = -1;
    size_t matched_len = 0;  // strictly < prompt.size() so >= 1 delta token remains for exact first-token logits/logprob
};

struct SlotPrefixCache {
    int num_slots = 1;
    std::vector<std::vector<int>> tokens;
    std::vector<std::vector<ImageSpanMeta>> img_spans;
    std::vector<uint64_t> last_used;
    uint64_t use_clock = 0;

    void init(int n_slots, size_t reserve_cap = 0) {
        num_slots = std::max(1, n_slots);
        tokens.assign(static_cast<size_t>(num_slots), {});
        img_spans.assign(static_cast<size_t>(num_slots), {});
        last_used.assign(static_cast<size_t>(num_slots), 0ull);
        use_clock = 0;
        if (reserve_cap > 0) {
            for (auto& v : tokens) v.reserve(reserve_cap);
        }
    }

    void touch(int s) {
        if (s >= 0 && s < num_slots) last_used[static_cast<size_t>(s)] = ++use_clock;
    }

    void reset_all() {
        for (int s = 0; s < num_slots; ++s) {
            tokens[static_cast<size_t>(s)].clear();
            img_spans[static_cast<size_t>(s)].clear();
            last_used[static_cast<size_t>(s)] = 0ull;
        }
    }

    void reset_slot(int s) {
        if (s < 0 || s >= num_slots) return;
        tokens[static_cast<size_t>(s)].clear();
        img_spans[static_cast<size_t>(s)].clear();
        last_used[static_cast<size_t>(s)] = 0ull;
    }

    // Call right after prefill_slot(s, input_tokens, append, ...) finishes.
    // Note: returned first_tok has NOT been stepped into KV yet, so only input_tokens are recorded!
    // `prompt_img_spans` (optional) holds absolute prompt-indexed image spans for the full prompt.
    void on_prefill_slot(
        int s,
        bool append,
        const std::vector<int>& input_tokens,
        int new_slot_pos,
        const std::vector<ImageSpanMeta>* prompt_img_spans = nullptr
    ) {
        if (s < 0 || s >= num_slots) return;
        auto& dst = tokens[static_cast<size_t>(s)];
        auto& dst_spans = img_spans[static_cast<size_t>(s)];
        if (!append) {
            dst_spans.clear();
            if (static_cast<int>(input_tokens.size()) == new_slot_pos) {
                dst = input_tokens;
                if (prompt_img_spans) {
                    for (const auto& sp : *prompt_img_spans) {
                        const uint64_t end_p = static_cast<uint64_t>(sp.start_pos) + static_cast<uint64_t>(sp.num_tokens);
                        if (end_p <= static_cast<uint64_t>(new_slot_pos)) {
                            dst_spans.push_back(sp);
                        }
                    }
                }
            } else {
                dst.clear();
            }
        } else {
            const size_t old_len = dst.size();
            if (static_cast<int>(old_len + input_tokens.size()) == new_slot_pos) {
                dst.insert(dst.end(), input_tokens.begin(), input_tokens.end());
                if (prompt_img_spans) {
                    for (const auto& sp : *prompt_img_spans) {
                        const uint64_t end_p = static_cast<uint64_t>(sp.start_pos) + static_cast<uint64_t>(sp.num_tokens);
                        if (static_cast<uint64_t>(sp.start_pos) >= static_cast<uint64_t>(old_len) &&
                            end_p <= static_cast<uint64_t>(new_slot_pos)) {
                            dst_spans.push_back(sp);
                        }
                    }
                }
            } else {
                dst.clear();
                dst_spans.clear();
            }
        }
        touch(s);
    }

    // Call right after fork_slot(src, dst).
    void on_fork_slot(int src, int dst, int src_pos, int dst_pos) {
        if (src < 0 || src >= num_slots || dst < 0 || dst >= num_slots) return;
        if (src == dst) {
            touch(src);
            return;
        }
        const auto& sv = tokens[static_cast<size_t>(src)];
        auto& dv = tokens[static_cast<size_t>(dst)];
        const auto& ss = img_spans[static_cast<size_t>(src)];
        auto& ds = img_spans[static_cast<size_t>(dst)];
        if (static_cast<int>(sv.size()) == src_pos && dst_pos == src_pos) {
            dv = sv;
            ds = ss;
        } else {
            dv.clear();
            ds.clear();
        }
        touch(src);
        touch(dst);
    }

    // Call right after decode_step / decode_step_batch steps `fed_token` into slot `s`.
    // Note: record `fed_token` (input stepped into KV), NEVER the newly sampled `next_token`!
    void on_step_slot(int s, int fed_token, int new_slot_pos) {
        if (s < 0 || s >= num_slots) return;
        auto& dst = tokens[static_cast<size_t>(s)];
        if (static_cast<int>(dst.size()) + 1 == new_slot_pos) {
            dst.push_back(fed_token);
        } else {
            dst.clear();
            img_spans[static_cast<size_t>(s)].clear();
        }
        touch(s);
    }

    // Call right after decode_step_mtp(anchor_token, ...) advances slot `s` from pos_before to pos_after.
    void on_mtp_step(int s, int anchor_token, const std::vector<int>& accepted, int pos_before, int pos_after) {
        if (s < 0 || s >= num_slots) return;
        auto& dst = tokens[static_cast<size_t>(s)];
        const int n_fed = pos_after - pos_before;
        if (n_fed >= 1 && static_cast<int>(dst.size()) == pos_before) {
            dst.push_back(anchor_token);
            for (int k = 0; k < n_fed - 1 && k < static_cast<int>(accepted.size()); ++k) {
                dst.push_back(accepted[static_cast<size_t>(k)]);
            }
            if (static_cast<int>(dst.size()) != pos_after) {
                dst.clear();
                img_spans[static_cast<size_t>(s)].clear();
            }
        } else {
            dst.clear();
            img_spans[static_cast<size_t>(s)].clear();
        }
        touch(s);
    }

    // Find slot with longest exact strict prefix of `prompt` (0 < len < prompt.size() and len == slot_pos[s]),
    // verifying both exact token IDs AND image-span hashes across [0, len).
    SlotPrefixMatch find_best_prefix_slot(
        const std::vector<int>& prompt,
        const int* slot_pos_arr,
        bool slot_zero_only = false,
        const std::vector<ImageSpanMeta>* prompt_img_spans = nullptr
    ) const {
        static const std::vector<ImageSpanMeta> kEmptySpans;
        const auto& new_spans = prompt_img_spans ? *prompt_img_spans : kEmptySpans;
        SlotPrefixMatch best{};
        const int limit = slot_zero_only ? 1 : num_slots;
        for (int s = 0; s < limit; ++s) {
            const auto& tv = tokens[static_cast<size_t>(s)];
            const size_t len = tv.size();
            if (len == 0 || len >= prompt.size()) continue;
            if (len != static_cast<size_t>(slot_pos_arr[s])) continue;
            if (len < best.matched_len) continue;
            if (len == best.matched_len && best.slot >= 0 &&
                last_used[static_cast<size_t>(s)] <= last_used[static_cast<size_t>(best.slot)]) {
                continue;
            }
            if (std::equal(tv.begin(), tv.end(), prompt.begin()) &&
                image_spans_prefix_match(len, img_spans[static_cast<size_t>(s)], new_spans)) {
                best.slot = s;
                best.matched_len = len;
            }
        }
        return best;
    }

    // Image-hash-aware longest common prefix length between slot `s` and `prompt`.
    size_t compute_lcp(
        int s,
        const std::vector<int>& prompt,
        const std::vector<ImageSpanMeta>* prompt_img_spans = nullptr
    ) const {
        if (s < 0 || s >= num_slots) return 0;
        static const std::vector<ImageSpanMeta> kEmptySpans;
        const auto& tv = tokens[static_cast<size_t>(s)];
        const size_t n_cmp = std::min(tv.size(), prompt.size());
        size_t lcp = 0;
        while (lcp < n_cmp && tv[lcp] == prompt[lcp]) ++lcp;
        return clamp_lcp_by_image_spans(
            lcp,
            img_spans[static_cast<size_t>(s)],
            prompt_img_spans ? *prompt_img_spans : kEmptySpans);
    }

    // Choose `count` distinct slots (excluding `keep_slot` if >= 0), preferring empty slots first, then LRU.
    std::vector<int> choose_victim_slots(int count, int keep_slot = -1) const {
        std::vector<int> cands;
        cands.reserve(static_cast<size_t>(num_slots));
        for (int s = 0; s < num_slots; ++s) {
            if (s != keep_slot) cands.push_back(s);
        }
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            const bool a_empty = tokens[static_cast<size_t>(a)].empty();
            const bool b_empty = tokens[static_cast<size_t>(b)].empty();
            if (a_empty != b_empty) return a_empty;
            const uint64_t lu_a = last_used[static_cast<size_t>(a)];
            const uint64_t lu_b = last_used[static_cast<size_t>(b)];
            if (lu_a != lu_b) return lu_a < lu_b;
            return a < b;
        });
        if (static_cast<int>(cands.size()) > count) {
            cands.resize(static_cast<size_t>(count));
        }
        return cands;
    }

    // Verify strict physical alignment invariant across all slots.
    bool check_invariants(const int* slot_pos_arr) const {
        for (int s = 0; s < num_slots; ++s) {
            const auto& tv = tokens[static_cast<size_t>(s)];
            if (!tv.empty() && tv.size() != static_cast<size_t>(slot_pos_arr[s])) {
                return false;
            }
        }
        return true;
    }
};

// Locate the invariant token prefix boundary strictly BEFORE the earliest image span
// (backing up past `<|content_image|>` and any immediately preceding `<|message_user|>`).
// Clients that release transient screenshots on later turns mutate the prompt starting
// at this boundary; pinning a prompt checkpoint here avoids full 0->N KV re-prefills.
inline size_t find_pre_image_ckpt_pos(
    const std::vector<int>& prompt,
    const std::vector<ImageSpanMeta>& img_metas,
    int tok_user_msg = 200000,
    int tok_content_image = 200005
) {
    if (img_metas.empty() || prompt.empty()) return 0;
    size_t first_img = prompt.size();
    for (const auto& m : img_metas) {
        if (static_cast<size_t>(m.start_pos) < first_img) {
            first_img = static_cast<size_t>(m.start_pos);
        }
    }
    if (first_img >= prompt.size()) return 0;
    size_t pos = first_img;
    if (pos > 0 && prompt[pos - 1] == tok_content_image) --pos;
    if (pos > 0 && prompt[pos - 1] == tok_user_msg) --pos;
    return pos;
}

}  // namespace inkd
