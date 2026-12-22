#pragma once
// Image embedding span metadata, image-hash-aware KV prefix LCP clamping,
// and `IKVE` v1 binary handoff loader for Inkling-2-Small multimodal prefill.
// Pure C++20 header (zero CUDA dependency so standalone CPU unit tests can include it).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkd {

struct ImageSpanMeta {
    uint32_t start_pos = 0;
    uint32_t num_tokens = 0;
    uint64_t hash64 = 0;

    bool operator==(const ImageSpanMeta& o) const {
        return start_pos == o.start_pos && num_tokens == o.num_tokens && hash64 == o.hash64;
    }
    bool operator!=(const ImageSpanMeta& o) const { return !(*this == o); }
};

struct PendingImageSpan {
    ImageSpanMeta meta;
    std::vector<uint16_t> bf16_embeds;  // [meta.num_tokens * hidden_size]
};

// Given a token-ID longest common prefix `token_lcp` between a cached sequence
// (with sorted, non-overlapping `cached_spans`) and a new prompt (with sorted,
// non-overlapping `new_spans`), returns the largest safe prefix length <= `token_lcp`
// where every position in [0, result) has identical token IDs AND identical image spans.
//
// Invariants enforced:
//  - Text-only fast path (both span lists empty): O(1), returns `token_lcp`.
//  - Same image at the same position/length -> full prefix preserved.
//  - Different image of identical resolution -> clamped to `start_pos` (never bogus KV hit).
//  - Image vs. literal text `<|unused_200054|>` -> clamped to `start_pos`.
//  - Partial overlap where `token_lcp` falls strictly inside an image span -> clamped to `start_pos`.
inline size_t clamp_lcp_by_image_spans(
    size_t token_lcp,
    const std::vector<ImageSpanMeta>& cached_spans,
    const std::vector<ImageSpanMeta>& new_spans
) {
    if (token_lcp == 0 || (cached_spans.empty() && new_spans.empty())) {
        return token_lcp;
    }

    size_t limit = token_lcp;
    size_t i = 0;
    size_t j = 0;
    const size_t nc = cached_spans.size();
    const size_t nn = new_spans.size();

    while (true) {
        const bool has_c = (i < nc) && (static_cast<size_t>(cached_spans[i].start_pos) < limit);
        const bool has_n = (j < nn) && (static_cast<size_t>(new_spans[j].start_pos) < limit);
        if (!has_c && !has_n) {
            break;
        }
        if (has_c && !has_n) {
            limit = std::min(limit, static_cast<size_t>(cached_spans[i].start_pos));
            break;
        }
        if (!has_c && has_n) {
            limit = std::min(limit, static_cast<size_t>(new_spans[j].start_pos));
            break;
        }
        const auto& cs = cached_spans[i];
        const auto& ns = new_spans[j];
        if (cs.start_pos != ns.start_pos) {
            limit = std::min(limit, static_cast<size_t>(std::min(cs.start_pos, ns.start_pos)));
            break;
        }
        if (cs.num_tokens != ns.num_tokens || cs.hash64 != ns.hash64) {
            limit = std::min(limit, static_cast<size_t>(cs.start_pos));
            break;
        }
        const size_t span_end = static_cast<size_t>(cs.start_pos) + static_cast<size_t>(cs.num_tokens);
        if (span_end > limit) {
            // Do not allow a prefix match to cut through the middle of an image span.
            limit = std::min(limit, static_cast<size_t>(cs.start_pos));
            break;
        }
        ++i;
        ++j;
    }
    return limit;
}

inline bool image_spans_prefix_match(
    size_t prefix_len,
    const std::vector<ImageSpanMeta>& cached_spans,
    const std::vector<ImageSpanMeta>& new_spans
) {
    return clamp_lcp_by_image_spans(prefix_len, cached_spans, new_spans) == prefix_len;
}

inline std::vector<ImageSpanMeta> extract_image_span_metas(const std::vector<PendingImageSpan>& spans) {
    std::vector<ImageSpanMeta> out;
    out.reserve(spans.size());
    for (const auto& s : spans) {
        out.push_back(s.meta);
    }
    return out;
}

// Loads `IKVE` v1 binary handoff file written by `inkd_vision.write_image_embeds_file`.
// Format (little-endian):
//   Header (16 bytes): magic[4]="IKVE", uint32 version=1, uint32 num_spans, uint32 hidden_size
//   Per span:          uint32 start_pos, uint32 num_tokens, uint64 hash64,
//                      uint16 bf16_embeds[num_tokens * hidden_size]
inline void load_image_embeds_file(
    const std::string& path,
    int expected_hidden_size,
    std::vector<PendingImageSpan>& out_spans
) {
    out_spans.clear();
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("IMG_EMBEDS: failed to open file: " + path);
    }
    struct FileCloser {
        FILE* f;
        ~FileCloser() {
            if (f) std::fclose(f);
        }
    } closer{fp};

    char magic[4] = {};
    uint32_t hdr[3] = {};
    if (std::fread(magic, 1, 4, fp) != 4 || std::fread(hdr, sizeof(uint32_t), 3, fp) != 3) {
        throw std::runtime_error("IMG_EMBEDS: truncated header in " + path);
    }
    if (std::memcmp(magic, "IKVE", 4) != 0) {
        throw std::runtime_error("IMG_EMBEDS: invalid magic in " + path);
    }
    const uint32_t version = hdr[0];
    const uint32_t num_spans = hdr[1];
    const uint32_t hidden_size = hdr[2];
    if (version != 1u) {
        throw std::runtime_error("IMG_EMBEDS: unsupported version " + std::to_string(version));
    }
    if (static_cast<int>(hidden_size) != expected_hidden_size) {
        throw std::runtime_error(
            "IMG_EMBEDS: hidden_size mismatch (got " + std::to_string(hidden_size) +
            ", expected " + std::to_string(expected_hidden_size) + ")");
    }
    if (num_spans > 4096u) {
        throw std::runtime_error("IMG_EMBEDS: excessive num_spans " + std::to_string(num_spans));
    }

    out_spans.reserve(num_spans);
    uint64_t prev_end = 0;
    for (uint32_t s = 0; s < num_spans; ++s) {
        uint32_t pos_tok[2] = {};
        uint64_t hash64 = 0;
        if (std::fread(pos_tok, sizeof(uint32_t), 2, fp) != 2 ||
            std::fread(&hash64, sizeof(uint64_t), 1, fp) != 1) {
            throw std::runtime_error("IMG_EMBEDS: truncated span header at index " + std::to_string(s));
        }
        const uint32_t start_pos = pos_tok[0];
        const uint32_t num_tokens = pos_tok[1];
        if (num_tokens == 0u) {
            throw std::runtime_error("IMG_EMBEDS: zero-length span at index " + std::to_string(s));
        }
        if (s > 0 && static_cast<uint64_t>(start_pos) < prev_end) {
            throw std::runtime_error("IMG_EMBEDS: spans must be strictly sorted and non-overlapping");
        }
        prev_end = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(num_tokens);

        const size_t elems = static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
        PendingImageSpan sp;
        sp.meta.start_pos = start_pos;
        sp.meta.num_tokens = num_tokens;
        sp.meta.hash64 = hash64;
        sp.bf16_embeds.resize(elems);
        if (std::fread(sp.bf16_embeds.data(), sizeof(uint16_t), elems, fp) != elems) {
            throw std::runtime_error("IMG_EMBEDS: truncated embedding payload at index " + std::to_string(s));
        }
        out_spans.push_back(std::move(sp));
    }

    // Ensure no trailing garbage
    int extra = std::fgetc(fp);
    if (extra != EOF) {
        throw std::runtime_error("IMG_EMBEDS: unexpected trailing bytes in " + path);
    }
}

}  // namespace inkd
