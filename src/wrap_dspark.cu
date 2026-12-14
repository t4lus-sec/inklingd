#include "inkling2/dspark.cu"
#include "tf_launchers.hpp"

namespace inkd {

void launch_dsp_mix(const uint16_t* taps, const float* alpha, const uint16_t* w, uint16_t* out, int rows, int taps_n, int C, float eps, cudaStream_t st) {
    tf_ink2_dsp_mix<<<rows, 512, 0, st>>>(taps, alpha, w, out, taps_n, C, eps);
}

void launch_dsp_addnorm(uint16_t* resid, const float* parts, int nparts, long long part_stride, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st) {
    tf_ink2_dsp_addnorm<<<rows, 512, 0, st>>>(resid, parts, nparts, part_stride, w, out, C, eps);
}

void launch_dsp_qk(const uint16_t* x, const uint16_t* qw, const uint16_t* kw, uint16_t* q, uint16_t* kc, uint16_t* vc, long long ld, int rows, int hq, int hk, int ring, int pos0, float eps, float theta, cudaStream_t st) {
    QkArgs qa{x, qw, kw, q, kc, vc, ld, hq, hk, ring, pos0, eps, theta};
    dim3 grid(rows, hq + hk, 1);
    tf_ink2_dsp_qk<<<grid, 64, 0, st>>>(qa);
}

void launch_dsp_attn(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* po, float* pml, uint16_t* out, int T, int hq, int hk, int ring, int lo, int hi, float scale, cudaStream_t st) {
    int c0 = lo / 1024;
    int chunks = hi / 1024 - c0 + 1;
    AttnArgs aa{q, kc, vc, po, pml, T, hq, hk, ring, lo, hi, c0, scale};
    dim3 grid(chunks, hk, 1);
    tf_ink2_dsp_attn<<<grid, 256, 0, st>>>(aa);
    tf_ink2_dsp_merge<<<T * hq, 128, 0, st>>>(po, pml, chunks, T * hq, out);
}

void launch_dsp_ctx(const uint16_t* hidden, const uint16_t* frnn, const uint16_t* W, const uint16_t* bias, float* out, int rows, int C, int R, cudaStream_t st) {
    tf_ink2_dsp_ctx<<<(3 * R + 7) / 8, 256, 0, st>>>(hidden, frnn, W, bias, out, rows, C, R);
}

void launch_dsp_rnn(const float* ctx, const uint16_t* W, const uint16_t* w1, const int* walk, int j, uint16_t* state, uint16_t* latent, int R, int C, cudaStream_t st) {
    tf_ink2_dsp_rnn<<<1, R, 0, st>>>(ctx, W, w1, walk, j, state, latent, R, C);
}

void launch_dsp_vocab(const uint16_t* base, const uint16_t* latent, const uint16_t* fold, const uint16_t* fbias, float cap, int valid, int nv, float* out, cudaStream_t st) {
    tf_ink2_dsp_vocab<<<(nv + 7) / 8, 256, 0, st>>>(base, latent, fold, fbias, cap, valid, nv, out);
}

void launch_dsp_mini_hidden(const uint16_t* y, long long ystride, const uint16_t* latent, const uint16_t* w, const uint16_t* bias, uint16_t* out, int width, int rank, cudaStream_t st) {
    dim3 grid((width + 7) / 8, 1, 1);
    tf_ink2_mini_hidden<<<grid, 256, 0, st>>>(y, ystride, latent, w, bias, out, width, rank);
}

}  // namespace inkd
