#pragma once
// Clean host-side C++ launchers for TensorFold's verified sm_120a Inkling-2 & EXL3 CUDA kernels (no -rdc overhead!).
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace inkd {

struct InkSeg {
    int row0, n, p0, pad;
    long long off;
};

struct InkMixArgs {
    const uint16_t* blocks[8];
    const void* partial;
    const float* query;
    const uint16_t* norm[3];
    uint16_t* out;
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

struct InkConvArgs {
    const void* x;
    float* state;
    const uint16_t* w;
    const float* dyn;
    const uint16_t* base;
    float* resid;
    uint16_t* out;
    const int4* segs;
    float* hist;
    const unsigned long long* hists;
    long long part_stride;
    long long state_stride;
    int parts, x_bf16, round_in, heads, C, rows, mode;
};

struct InkRewindSite {
    float* state;
    long long hist, backup;
    int C, pad;
};

// ops.cu wrappers
void launch_ink2_embed(const int* ids, const uint16_t* table, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st);
void launch_ink2_mix(const InkMixArgs& a, bool wide, cudaStream_t st,
                     bool blocks_prenormed = false,
                     const float* block_rrs = nullptr, int rrs_stride = 0);
void launch_ink2_rowdot(const uint16_t* x, const uint16_t* W, void* out, int rows, int J, int C, int out_bf16, int act, cudaStream_t st);
void launch_ink2_topk(const float* scores, const float* bias, int* pick, float* wts, int rows, int E, int K, float scale, cudaStream_t st);
void launch_ink2_conv(const InkConvArgs& a, cudaStream_t st);
void launch_ink2_conv_batched(const InkConvArgs& a, int n_segs, int max_seg_rows, cudaStream_t st);
void launch_ink2_conv_rewind(const InkRewindSite* sites, const char* backup, const char* hist, int n_sites, int max_C, int slot, int row0, int n_keep, cudaStream_t st);
void launch_ink2_softcap(float* x, long long n, float cap, cudaStream_t st);
void launch_ink2_top1(const float* x, long long stride, int rows, int n, int base, float* val, int* id, cudaStream_t st);

// attention.cu wrappers
void launch_ink2_prep(
    const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* rel_raw,
    const uint16_t* q_scale, const uint16_t* rel_scale, const int* rpos, const int* rseg, const InkSeg* segs,
    uint16_t* q_out, uint16_t* rel_out, uint16_t* kc, uint16_t* vc,
    int rows, int heads, int kv_heads, int ring, int global,
    float qk_clip, float rel_clip, float floor_pos, float alpha, float eps, cudaStream_t st);

void launch_ink2_rel_table(const uint16_t* rel, const uint16_t* proj, uint16_t* tab, int rows_x_heads, cudaStream_t st);

void launch_ink2_attn(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* tab,
    const InkSeg* segs, const int2* tiles, float* part_o, float2* part_ml,
    int n_tiles, int grid_z, int heads, int kv_heads, int ring, int window, int chunk, int c0, int chunks,
    float scale, int split, bool fold_global, cudaStream_t st);

void launch_ink2_merge(
    const float* part_o, const float2* part_ml, const uint16_t* sink, const uint16_t* gate,
    const int* rpos, uint16_t* out, int rows, int heads, int window, int chunk, int c0, int chunks, int subs, cudaStream_t st);

// prompt_attention.cu wrappers (128-pair 3-stage cp.async + ldmatrix4 + fused SWA rel_table/sink/gate!)
void prewarm_prompt_attn_smem();
void launch_ink2_attn_prompt(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* tab,
    const InkSeg* segs, float* part_o, float2* part_ml,
    int rows, int grid_z, int heads, int kv_heads, int ring, int chunk, int c0, int chunks,
    float scale, cudaStream_t st);

void launch_ink2_attn_slide(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
    const uint16_t* rel, const uint16_t* proj, const InkSeg* segs,
    const uint16_t* sink, const uint16_t* gate, uint16_t* out,
    int rows, int heads, int kv_heads, int ring, int window, int chunk,
    float scale, cudaStream_t st);

// exl3_experts.cu wrappers (CB_MCG = 1!)
void launch_exl3_group(const int* pick, int* uids, int* ucount, int* members, int rows, int slots, int experts, int maxm, cudaStream_t st);
void launch_exl3_rot_in(const uint16_t* x_bf16, int x_stride, const int* pick, const half* suh0, const half* suh1, half* out0, half* out1, int P, int K, int slots, int experts, cudaStream_t st);
void launch_exl3_rot_in_wave(const uint16_t* x_bf16, int x_stride, const int* members, const int* pick, const half* suh0, const half* suh1, half* out0, half* out1, int n_wave_pairs, int K, int slots, int experts, cudaStream_t st);
void launch_exl3_grouped_mcg(
    int bits,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1,
    const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int sk, int maxm, int slots, int nexp_max, int mats, int standard, cudaStream_t st,
    int cb = 1, uint32_t k2_mask = 0);
void launch_exl3_gateup_capped(
    const float* z, const int* pick, const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st);
void launch_exl3_gateup_capped_subset(
    const float* z, const int* pick, const int* subset, int n_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st);
void launch_exl3_prompt_gu(
    int bits_g, const half* x0, const half* x1, const int64_t* tp_g, const int64_t* tp_u,
    const int* items, const int* counts, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int n_items, const int* k2_g, cudaStream_t st);
void launch_exl3_prompt_down(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* counts, const int* members,
    const half* svh_d, float* y, int K, int D, int n_items, const int* k2_d, cudaStream_t st);
void launch_exl3_prompt_down_accum(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* counts, const int* members,
    const half* svh_d, const float* wts, float* mlp_out, int K, int D, int slots, int n_items, const int* k2_d, cudaStream_t st);
void launch_exl3_prompt_gu_v2(
    int bits_g, const half* x0, const half* x1, const int64_t* tp_g, const int64_t* tp_u,
    const int* items, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64,
    cudaStream_t st, bool contig_x = false,
    int cb = 1, uint32_t k2_mask = 0, const int* k2_filter = nullptr);
void launch_exl3_prompt_down_v2(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* members,
    const half* svh_d, const float* wts, float* out_buf,
    int K, int D, int slots, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64,
    bool do_accum, cudaStream_t st,
    const float* wts_k6_opt = nullptr, float* out_k6_opt = nullptr,
    int cb = 1, uint32_t k2_mask = 0, const int* k2_filter = nullptr);
void launch_exl3_down_combine(
    const float* z, const int* pick, const half* svh_d, float* y, const float* wts, float* out,
    int rows, int d, int sk, int experts, int slots, cudaStream_t st);
void launch_exl3_down_items_mcg(
    int bits, const half* xd, const int64_t* tp_d, const int* k2_d,
    const int* uids, const int* ucount, const int* members,
    const half* svh_d, float* y, int k, int d, int nexp_max, cudaStream_t st);
void launch_exl3_gateup_fold_mcg(
    int bits, const half* x0, const half* x1, const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1, const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int nexp_max, cudaStream_t st);
void launch_exl3_grouped_mcg_m8(
    int bits, int mode,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1,
    const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int sk, int maxm, int slots, int nexp_max, int mats, int standard, cudaStream_t st,
    int cb = 1, uint32_t k2_mask = 0);
void launch_exl3_gateup_fused_m8(
    int bits,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* uids, const int* ucount, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int k, int n, int nexp_max, float gate_cap, float up_cap, cudaStream_t st);
void launch_exl3_down_fused_m8(
    int bits, const half* xd, const int64_t* tp_d,
    const int* uids, const int* ucount, const int* members,
    const half* svh_d, float* y, int k, int d, int nexp_max, cudaStream_t st);
struct RamTpPatch {
    int count = 0;
    int e[32] = {};
    int64_t g[32] = {};
    int64_t u[32] = {};
    int64_t d[32] = {};
};

struct VramSwapPatch {
    int count = 0;
    int e_in[12] = {};
    int e_out[12] = {};
    int64_t g[12] = {};
    int64_t u[12] = {};
    int64_t d[12] = {};
};

void launch_ink_patch_ram_tp(
    int64_t* d_tp_g, int64_t* d_tp_u, int64_t* d_tp_d, const RamTpPatch& patch, cudaStream_t st);
void launch_ink_patch_vram_swaps(
    int64_t* d_tp_vram_g, int64_t* d_tp_vram_u, int64_t* d_tp_vram_d, uint8_t* d_in_vram,
    const VramSwapPatch& patch, cudaStream_t st);

void launch_exl3_gateup_capped_fast(
    const float* z, const int* pick, const int* subset, int n_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st);
void launch_exl3_gateup_capped_fast_dev(
    const float* z, const int* pick, const int* subset, const int* d_n_pairs, int max_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st);
void launch_exl3_down_combine_fast(
    const float* z, const int* pick, const half* svh_d, float* y_opt, const float* wts, float* out,
    int rows, int d, int sk, int experts, int slots, cudaStream_t st, const uint16_t* sh_out_bf16 = nullptr);

// dspark.cu + act_rows.cu wrappers (Block-8 MTP DSpark!)
void launch_dsp_mix(const uint16_t* taps, const float* alpha, const uint16_t* w, uint16_t* out, int rows, int taps_n, int C, float eps, cudaStream_t st);
void launch_dsp_rmsnorm_f32_to_bf16(const float* src_f32, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st);
void launch_dsp_addnorm(uint16_t* resid, const float* parts, int nparts, long long part_stride, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st);
void launch_dsp_qk(const uint16_t* x, const uint16_t* qw, const uint16_t* kw, uint16_t* q, uint16_t* kc, uint16_t* vc, long long ld, int rows, int hq, int hk, int ring, int pos0, float eps, float theta, cudaStream_t st, const int* d_pos0 = nullptr);
void launch_dsp_attn(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* po, float* pml, uint16_t* out, int T, int hq, int hk, int ring, int lo, int hi, float scale, cudaStream_t st);
void launch_dsp_swiglu(const uint16_t* gate, const uint16_t* up, uint16_t* out, int rows, int inter, cudaStream_t st);
void launch_dsp_ctx(const uint16_t* hidden, const uint16_t* frnn, const uint16_t* W, const uint16_t* bias, float* out, int rows, int C, int R, cudaStream_t st);
void launch_dsp_rnn(const float* ctx, const uint16_t* W, const uint16_t* w1, const int* walk, int j, uint16_t* state, uint16_t* latent, int R, int C, cudaStream_t st);
void launch_dsp_vocab(const uint16_t* base, const uint16_t* latent, const uint16_t* fold, const uint16_t* fbias, float cap, int valid, int nv, float* out, cudaStream_t st);
void launch_dsp_mini_hidden(const uint16_t* y, long long ystride, const uint16_t* latent, const uint16_t* w, const uint16_t* bias, uint16_t* out, int width, int rank, cudaStream_t st);

}  // namespace inkd
