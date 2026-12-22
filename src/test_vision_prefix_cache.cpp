// Standalone pure-CPU unit test for Inkling-2 multimodal vision spans,
// image-hash-aware KV prefix cache LCP clamping, SlotPrefixCache, and IKVE v1 binary loader.
#include "inkd_vision_spans.hpp"
#include "slot_prefix_cache.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace inkd;

static void write_raw_ikve(const std::string& path, const std::vector<PendingImageSpan>& spans, uint32_t hidden_size,
                           const char* magic = "IKVE", uint32_t version = 1, bool add_trailing = false) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    assert(fp != nullptr);
    std::fwrite(magic, 1, 4, fp);
    uint32_t hdr[3] = {version, static_cast<uint32_t>(spans.size()), hidden_size};
    std::fwrite(hdr, sizeof(uint32_t), 3, fp);
    for (const auto& s : spans) {
        uint32_t pt[2] = {s.meta.start_pos, s.meta.num_tokens};
        std::fwrite(pt, sizeof(uint32_t), 2, fp);
        std::fwrite(&s.meta.hash64, sizeof(uint64_t), 1, fp);
        std::fwrite(s.bf16_embeds.data(), sizeof(uint16_t), s.bf16_embeds.size(), fp);
    }
    if (add_trailing) {
        uint8_t z = 0;
        std::fwrite(&z, 1, 1, fp);
    }
    std::fclose(fp);
}

int main(int argc, char** argv) {
    // 1. Direct clamp_lcp_by_image_spans tests
    {
        // Text-only fast path
        assert(clamp_lcp_by_image_spans(500, {}, {}) == 500);
        assert(image_spans_prefix_match(500, {}, {}));

        const ImageSpanMeta imgA{10, 256, 0x1111222233334444ull};
        const ImageSpanMeta imgB{10, 256, 0x9999888877776666ull};  // DIFFERENT image, IDENTICAL resolution!
        const ImageSpanMeta imgC{300, 192, 0xAAAABBBBCCCCDDDDull};
        const ImageSpanMeta imgD{300, 192, 0xDEADBEAF12345678ull};

        // Same image -> full LCP hit
        assert(clamp_lcp_by_image_spans(500, {imgA}, {imgA}) == 500);
        assert(image_spans_prefix_match(500, {imgA}, {imgA}));

        // Different image of identical resolution -> clamped to start_pos=10!
        assert(clamp_lcp_by_image_spans(500, {imgA}, {imgB}) == 10);
        assert(!image_spans_prefix_match(500, {imgA}, {imgB}));
        assert(image_spans_prefix_match(10, {imgA}, {imgB}));

        // Multi-image: img 1 matches, img 2 differs -> clamped to img 2 start_pos=300!
        assert(clamp_lcp_by_image_spans(600, {imgA, imgC}, {imgA, imgD}) == 300);
        assert(image_spans_prefix_match(280, {imgA, imgC}, {imgA, imgD}));
        assert(!image_spans_prefix_match(500, {imgA, imgC}, {imgA, imgD}));

        // Cached image vs literal text <|unused_200054|> tokens -> clamped to 10!
        assert(clamp_lcp_by_image_spans(500, {imgA}, {}) == 10);
        // Cached text vs new image -> clamped to 10!
        assert(clamp_lcp_by_image_spans(500, {}, {imgA}) == 10);

        // Partial overlap where token_lcp lands inside image span -> clamped to start_pos=10!
        assert(clamp_lcp_by_image_spans(100, {imgA}, {imgA}) == 10);

        // Different num_tokens at same start_pos -> clamped to 10!
        const ImageSpanMeta imgA_short{10, 128, 0x1111222233334444ull};
        assert(clamp_lcp_by_image_spans(500, {imgA}, {imgA_short}) == 10);

        // Span starting strictly AFTER token_lcp does not affect prefix [0, token_lcp)!
        assert(clamp_lcp_by_image_spans(280, {imgA}, {imgA, imgC}) == 280);
        assert(image_spans_prefix_match(280, {imgA}, {imgA, imgC}));
    }

    // 2. SlotPrefixCache end-to-end multi-turn tests
    {
        SlotPrefixCache sc;
        sc.init(2);
        int slot_pos[2] = {0, 0};

        // Turn 1: prompt = [0..9] + 256x(200054) + [266..279] (len 280) with imgA
        std::vector<int> p1(280, 7);
        for (int i = 10; i < 266; ++i) p1[i] = 200054;
        const std::vector<ImageSpanMeta> s1 = {{10, 256, 0x1111222233334444ull}};
        slot_pos[0] = static_cast<int>(p1.size());
        sc.on_prefill_slot(0, /*append=*/false, p1, slot_pos[0], &s1);

        // Turn 2a: SAME image + follow-up text (len 320) -> MUST be exact live KV hit of 280!
        std::vector<int> p2_same = p1;
        p2_same.resize(320, 9);
        SlotPrefixMatch m_same = sc.find_best_prefix_slot(p2_same, slot_pos, true, &s1);
        assert(m_same.slot == 0 && m_same.matched_len == 280);

        // Turn 2b: DIFFERENT image of IDENTICAL resolution (identical token IDs!) -> MUST MISS!
        const std::vector<ImageSpanMeta> s1_diff = {{10, 256, 0x9999888877776666ull}};
        SlotPrefixMatch m_diff = sc.find_best_prefix_slot(p2_same, slot_pos, true, &s1_diff);
        assert(m_diff.slot == -1 && m_diff.matched_len == 0);
        assert(sc.compute_lcp(0, p2_same, &s1_diff) == 10);

        // Turn 2c: Pure text request with identical token IDs (no image spans) -> MUST MISS!
        SlotPrefixMatch m_txt = sc.find_best_prefix_slot(p2_same, slot_pos, true, nullptr);
        assert(m_txt.slot == -1);
        assert(sc.compute_lcp(0, p2_same, nullptr) == 10);

        // Turn 2d: Append a second image at pos [290..354) on top of live hit!
        std::vector<int> p2_img2 = p1;
        p2_img2.resize(360, 11);
        for (int i = 290; i < 354; ++i) p2_img2[i] = 200054;
        const std::vector<ImageSpanMeta> s12 = {
            {10, 256, 0x1111222233334444ull},
            {290, 64, 0x5555666677778888ull},
        };
        std::vector<int> suffix(p2_img2.begin() + 280, p2_img2.end());
        slot_pos[0] = static_cast<int>(p2_img2.size());
        sc.on_prefill_slot(0, /*append=*/true, suffix, slot_pos[0], &s12);
        assert(sc.img_spans[0].size() == 2);

        // Fork slot 0 -> slot 1 preserves both image spans!
        slot_pos[1] = slot_pos[0];
        sc.on_fork_slot(0, 1, slot_pos[0], slot_pos[1]);
        assert(sc.img_spans[1] == sc.img_spans[0]);

        // Turn 3 with same two images -> hit of 360!
        std::vector<int> p3 = p2_img2;
        p3.push_back(42);
        SlotPrefixMatch m3 = sc.find_best_prefix_slot(p3, slot_pos, false, &s12);
        assert(m3.slot >= 0 && m3.matched_len == 360);

        // Turn 3 with second image replaced -> MISS, LCP clamped to 290!
        const std::vector<ImageSpanMeta> s12_bad = {
            {10, 256, 0x1111222233334444ull},
            {290, 64, 0xDEADBEEF00000001ull},
        };
        SlotPrefixMatch m3_bad = sc.find_best_prefix_slot(p3, slot_pos, false, &s12_bad);
        assert(m3_bad.slot == -1);
        assert(sc.compute_lcp(0, p3, &s12_bad) == 290);
    }

    // 3. IKVE v1 binary loader round-trip & corruption rejection
    {
        const std::string tmp = "/dev/shm/inkd_test_ikve_unit.bin";
        PendingImageSpan sp0;
        sp0.meta = {12, 3, 0xABCDEF0123456789ull};
        sp0.bf16_embeds.resize(3 * 4608);
        for (size_t i = 0; i < sp0.bf16_embeds.size(); ++i) sp0.bf16_embeds[i] = static_cast<uint16_t>((i * 17) & 0xFFFF);
        PendingImageSpan sp1;
        sp1.meta = {40, 2, 0x0123456789ABCDEFull};
        sp1.bf16_embeds.resize(2 * 4608, 0x3F80);

        write_raw_ikve(tmp, {sp0, sp1}, 4608);
        std::vector<PendingImageSpan> loaded;
        load_image_embeds_file(tmp, 4608, loaded);
        assert(loaded.size() == 2);
        assert(loaded[0].meta == sp0.meta && loaded[0].bf16_embeds == sp0.bf16_embeds);
        assert(loaded[1].meta == sp1.meta && loaded[1].bf16_embeds == sp1.bf16_embeds);

        // Wrong hidden_size must throw
        bool threw = false;
        try {
            load_image_embeds_file(tmp, 4096, loaded);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);

        // Wrong magic must throw
        write_raw_ikve(tmp, {sp0}, 4608, "NOPE");
        threw = false;
        try {
            load_image_embeds_file(tmp, 4608, loaded);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);

        // Trailing bytes must throw
        write_raw_ikve(tmp, {sp0}, 4608, "IKVE", 1, /*add_trailing=*/true);
        threw = false;
        try {
            load_image_embeds_file(tmp, 4608, loaded);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);

        // Overlapping spans must throw
        PendingImageSpan sp_ov = sp1;
        sp_ov.meta.start_pos = 14;  // overlaps sp0 [12..15)
        write_raw_ikve(tmp, {sp0, sp_ov}, 4608);
        threw = false;
        try {
            load_image_embeds_file(tmp, 4608, loaded);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
        std::remove(tmp.c_str());
    }

    // 4. Pre-image checkpoint boundary tests (transient screenshot release KV preservation)
    {
        constexpr int kUser = 200000;
        constexpr int kCImg = 200005;
        constexpr int kCTxt = 200004;
        constexpr int kImg  = 200054;
        constexpr int kEnd  = 200010;

        // 4a. [Image, Text] layout (s0ma browser_see / desktop_view / /img)
        std::vector<int> p_with(300, 7);
        p_with.push_back(kUser);
        p_with.push_back(kCImg);
        const uint32_t img_start = static_cast<uint32_t>(p_with.size()); // 302
        for (int i = 0; i < 629; ++i) p_with.push_back(kImg);
        p_with.push_back(kEnd);
        p_with.push_back(kUser);
        p_with.push_back(kCTxt);
        p_with.push_back(42);
        p_with.push_back(kEnd);

        std::vector<int> p_released(300, 7);
        p_released.push_back(kUser);
        p_released.push_back(kCTxt);
        p_released.push_back(42);
        p_released.push_back(kEnd);

        const std::vector<ImageSpanMeta> spans = {{img_start, 629, 0xABCD1234ull}};
        const size_t ckpt_pos = find_pre_image_ckpt_pos(p_with, spans, kUser, kCImg);
        assert(ckpt_pos == 300);
        // The prefix [0..ckpt_pos) must be an exact prefix of p_released with empty img_spans!
        assert(std::equal(p_with.begin(), p_with.begin() + ckpt_pos, p_released.begin()));
        assert(image_spans_prefix_match(ckpt_pos, {}, {}));

        // 4b. [Text, Image] layout: backing up past <|message_user|><|content_image|> lands right after text <|end_message|>
        std::vector<int> p_ti(300, 7);
        p_ti.push_back(kUser);
        p_ti.push_back(kCTxt);
        p_ti.push_back(42);
        p_ti.push_back(kEnd); // idx 303 -> prefix len 304
        p_ti.push_back(kUser);
        p_ti.push_back(kCImg);
        const uint32_t ti_img_start = static_cast<uint32_t>(p_ti.size()); // 306
        for (int i = 0; i < 64; ++i) p_ti.push_back(kImg);
        p_ti.push_back(kEnd);
        const std::vector<ImageSpanMeta> ti_spans = {{ti_img_start, 64, 0x1234ABCDull}};
        assert(find_pre_image_ckpt_pos(p_ti, ti_spans, kUser, kCImg) == 304);

        // 4c. Multi-image: picks earliest image span even if unsorted
        const std::vector<ImageSpanMeta> multi = {
            {static_cast<uint32_t>(p_with.size() - 2), 1, 0x2ull},
            {img_start, 629, 0x1ull},
        };
        assert(find_pre_image_ckpt_pos(p_with, multi, kUser, kCImg) == 300);

        // 4d. Empty spans -> 0
        assert(find_pre_image_ckpt_pos(p_with, {}, kUser, kCImg) == 0);
    }

    // 5. Optional Python-generated IKVE cross-language verification if path passed in argv[1]
    if (argc >= 2) {
        std::vector<PendingImageSpan> loaded;
        load_image_embeds_file(argv[1], 4608, loaded);
        assert(!loaded.empty());
        std::cout << "CROSS_LANG_IKVE_OK spans=" << loaded.size()
                  << " first_pos=" << loaded[0].meta.start_pos
                  << " first_toks=" << loaded[0].meta.num_tokens
                  << " first_hash=" << loaded[0].meta.hash64 << "\n";
    }

    std::cout << "ALL_VISION_PREFIX_CACHE_TESTS_PASSED\n";
    return 0;
}
