#include "inkling2/ops.cu"
#include "tf_launchers.hpp"
#include <cstring>

namespace inkd {

void launch_ink2_embed(const int* ids, const uint16_t* table, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st) {
    tf_ink2_embed<<<rows, 256, 0, st>>>(ids, table, w, out, C, eps);
}

void launch_ink2_mix(const InkMixArgs& a, bool wide, cudaStream_t st,
                     bool blocks_prenormed, const float* block_rrs, int rrs_stride) {
    MixArgs ma;
    static_assert(sizeof(MixArgs) == sizeof(InkMixArgs), "MixArgs size mismatch");
    std::memcpy(&ma, &a, sizeof(MixArgs));
    if (blocks_prenormed) {
        if (wide)
            tf_ink2_mix_rows_prenorm<<<a.rows, 512, 0, st>>>(ma, block_rrs, rrs_stride);
        else
            tf_ink2_mix_prenorm<<<a.rows, 512, 0, st>>>(ma, block_rrs, rrs_stride);
    } else {
        if (wide)
            tf_ink2_mix_rows<<<a.rows, 512, 0, st>>>(ma);
        else
            tf_ink2_mix<<<a.rows, 512, 0, st>>>(ma);
    }
}

void launch_ink2_rowdot(const uint16_t* x, const uint16_t* W, void* out, int rows, int J, int C, int out_bf16, int act, cudaStream_t st) {
    dim3 grid(rows, (J + 7) / 8, 1);
    tf_ink2_rowdot<<<grid, 256, 0, st>>>(x, W, out, J, C, out_bf16, act);
}

void launch_ink2_topk(const float* scores, const float* bias, int* pick, float* wts, int rows, int E, int K, float scale, cudaStream_t st) {
    tf_ink2_topk<<<rows, 512, 0, st>>>(scores, bias, pick, wts, E, K, scale);
}

void launch_ink2_conv(const InkConvArgs& a, cudaStream_t st) {
    ConvArgs ca;
    static_assert(sizeof(ConvArgs) == sizeof(InkConvArgs), "ConvArgs size mismatch");
    std::memcpy(&ca, &a, sizeof(ConvArgs));
    dim3 grid((a.C + 127) / 128, 1, (a.rows + 31) / 32);
    tf_ink2_conv<<<grid, 128, 0, st>>>(ca);
}

void launch_ink2_conv_batched(const InkConvArgs& a, int n_segs, int max_seg_rows, cudaStream_t st) {
    ConvArgs ca;
    static_assert(sizeof(ConvArgs) == sizeof(InkConvArgs), "ConvArgs size mismatch");
    std::memcpy(&ca, &a, sizeof(ConvArgs));
    dim3 grid((a.C + 127) / 128, n_segs, (max_seg_rows + 31) / 32);
    tf_ink2_conv<<<grid, 128, 0, st>>>(ca);
}

void launch_ink2_conv_rewind(const InkRewindSite* sites, const char* backup, const char* hist, int n_sites, int max_C, int slot, int row0, int n_keep, cudaStream_t st) {
    static_assert(sizeof(RewindSite) == sizeof(InkRewindSite), "RewindSite size mismatch");
    dim3 grid((max_C + 127) / 128, n_sites, 1);
    tf_ink2_conv_rewind<<<grid, 128, 0, st>>>(reinterpret_cast<const RewindSite*>(sites), backup, hist, slot, row0, n_keep);
}

void launch_ink2_softcap(float* x, long long n, float cap, cudaStream_t st) {
    int blk = 256;
    int grd = static_cast<int>((n + blk - 1) / blk);
    tf_ink2_softcap<<<grd, blk, 0, st>>>(x, n, cap);
}

void launch_ink2_top1(const float* x, long long stride, int rows, int n, int base, float* val, int* id, cudaStream_t st) {
    tf_ink2_top1<<<rows, 1024, 0, st>>>(x, stride, n, base, val, id);
}

}  // namespace inkd
