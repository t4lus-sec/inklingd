#include "inkling2/prompt_attention.cu"
#include "tf_launchers.hpp"

namespace inkd {

static void ensure_prompt_smem() {
    static bool done = false;
    if (!done) {
        constexpr int kSmemBytes = 98304;  // 96 KiB
        cudaFuncSetAttribute(tf_ink2_attn_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
        cudaFuncSetAttribute(tf_ink2_attn_slide, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
        done = true;
    }
}

void prewarm_prompt_attn_smem() {
    ensure_prompt_smem();
}

void launch_ink2_attn_prompt(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* tab,
    const InkSeg* segs, float* part_o, float2* part_ml,
    int rows, int grid_z, int heads, int kv_heads, int ring, int chunk, int c0, int chunks,
    float scale, cudaStream_t st) {
    static_assert(sizeof(ink2p::Seg) == sizeof(InkSeg), "prompt Seg size mismatch");
    ensure_prompt_smem();
    int total = rows * (heads / kv_heads);
    int grid_x = (total + ink2p::kPairs - 1) / ink2p::kPairs;
    dim3 grid(grid_x, kv_heads, grid_z);
    tf_ink2_attn_prompt<<<grid, ink2p::kThreads, 98304, st>>>(
        q, kc, vc, tab, reinterpret_cast<const ink2p::Seg*>(segs),
        part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale);
}

void launch_ink2_attn_slide(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
    const uint16_t* rel, const uint16_t* proj, const InkSeg* segs,
    const uint16_t* sink, const uint16_t* gate, uint16_t* out,
    int rows, int heads, int kv_heads, int ring, int window, int chunk,
    float scale, cudaStream_t st) {
    static_assert(sizeof(ink2p::Seg) == sizeof(InkSeg), "prompt Seg size mismatch");
    ensure_prompt_smem();
    int total = rows * (heads / kv_heads);
    int grid_x = (total + ink2p::kPairs - 1) / ink2p::kPairs;
    dim3 grid(grid_x, kv_heads, 1);
    tf_ink2_attn_slide<<<grid, ink2p::kThreads, 98304, st>>>(
        q, kc, vc, rel, proj, reinterpret_cast<const ink2p::Seg*>(segs),
        sink, gate, out, heads, kv_heads, ring, window, chunk, scale);
}

}  // namespace inkd
