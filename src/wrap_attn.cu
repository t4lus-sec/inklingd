#include "inkling2/attention.cu"
#include "tf_launchers.hpp"

namespace inkd {

void launch_ink2_prep(
    const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* rel_raw,
    const uint16_t* q_scale, const uint16_t* rel_scale, const int* rpos, const int* rseg, const InkSeg* segs,
    uint16_t* q_out, uint16_t* rel_out, uint16_t* kc, uint16_t* vc,
    int rows, int heads, int kv_heads, int ring, int global,
    float qk_clip, float rel_clip, float floor_pos, float alpha, float eps, cudaStream_t st) {
    static_assert(sizeof(Seg) == sizeof(InkSeg), "Seg size mismatch");
    dim3 grid(rows, heads + 2 * kv_heads, 1);
    tf_ink2_prep<<<grid, 32, 0, st>>>(
        q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg,
        reinterpret_cast<const Seg*>(segs), q_out, rel_out, kc, vc,
        heads, kv_heads, ring, global, qk_clip, rel_clip, floor_pos, alpha, eps);
}

void launch_ink2_rel_table(const uint16_t* rel, const uint16_t* proj, uint16_t* tab, int rows_x_heads, cudaStream_t st) {
    tf_ink2_rel_table<<<rows_x_heads, 256, 0, st>>>(rel, proj, tab);
}

void launch_ink2_attn(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* tab,
    const InkSeg* segs, const int2* tiles, float* part_o, float2* part_ml,
    int n_tiles, int grid_z, int heads, int kv_heads, int ring, int window, int chunk, int c0, int chunks,
    float scale, int split, bool fold_global, cudaStream_t st) {
    dim3 grid(n_tiles, kv_heads, grid_z);
    if (fold_global) {
        tf_ink2_attn_fold<<<grid, 128, 0, st>>>(
            q, kc, vc, tab, reinterpret_cast<const Seg*>(segs), tiles,
            part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale);
    } else {
        tf_ink2_attn<<<grid, 128, 0, st>>>(
            q, kc, vc, tab, reinterpret_cast<const Seg*>(segs), tiles,
            part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split);
    }
}

void launch_ink2_merge(
    const float* part_o, const float2* part_ml, const uint16_t* sink, const uint16_t* gate,
    const int* rpos, uint16_t* out, int rows, int heads, int window, int chunk, int c0, int chunks, int subs, cudaStream_t st) {
    tf_ink2_merge<<<rows * heads, 128, 0, st>>>(part_o, part_ml, sink, gate, rpos, out, heads, window, chunk, c0, chunks, subs);
}

}  // namespace inkd
