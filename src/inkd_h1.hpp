#pragma once
// Exact Mid-Forward MTP Verify-Row Cutoff (ds41d Ch. 47, commit ce79cba, DS41_H1).
//
// Mathematical stopping-time guarantee (100% lossless exact distribution):
// - At the start of a B=1 MTP verify step (rows > 1), snapshot each expert's residency tier
//   (VRAM = 1 -> 0 ms, RAM = 0 -> ram_ms ~ 0.18-0.32 ms) BEFORE any demands of this step run.
// - At layer l (0 <= l < n_layers - 1), row i's private cost is the cost of experts selected by
//   row i that NO row < i selected (using the step-start snapshot).
// - Cumulative private cost `spent[i]` extrapolated over remaining layers `left = n_layers/(l+1) - 1`
//   and rows `i..m-1` (`m - i` rows) is compared against `theta * worth(i) * tok_ms`, where
//   `worth(i) = sum_{j=i}^{m-1} accept^j`.
// - Because the cut decision for row i reads ONLY rows 0..i (inputs [anchor, d_0..d_{i-1}]),
//   whether draft d_i (verified by row i) is kept is a stopping time of the drafted prefix ->
//   exact target distribution! Row i-1 still verifies d_{i-1}; if all kept drafts pass, no bonus token.
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace inkd {

struct H1Config {
    bool enable = false;     // --h1 0|1 (default 0, opt-in)
    double theta = 2.5;      // --h1-theta (default 2.5)
    double accept = 0.73;    // geometric expected per-draft acceptance rate a
    double tok_ms = 24.0;    // marginal value of an accepted token (ms)
    double ram_ms = 0.24;    // private cold-RAM expert load cost (ms, ~0.18-0.32 ms)
};

struct H1StepState {
    bool active = false;
    H1Config cfg;
    std::vector<uint8_t> snap;     // [n_layers * n_experts], bit 0 = in_vram
    std::array<double, 8> spent{}; // cumulative private cold-RAM cost per row i in [1..7]
    uint64_t cuts = 0;             // cuts triggered in this step (0 or >=1)
    uint64_t rows_saved = 0;       // verify rows dropped in this step
};

// Pure stopping-time evaluator for layer `l` (0 <= l < n_layers).
// Updates `spent[1..m-1]` and returns `new_m` in [1, m].
// When `new_m < m`, rows `new_m .. m-1` are truncated immediately before layer `l`'s RAM expert staging
// and remain truncated for layers `l+1 .. n_layers-1` and final unembed.
inline int h1_eval_layer_cut(
    int l,
    int n_layers,
    int m,
    int top_k,
    const int* selected,
    const uint8_t* snap_layer,
    int n_experts,
    const H1Config& cfg,
    double* spent
) {
    if (!cfg.enable || m < 2 || l < 0 || l >= n_layers || !selected || !snap_layer || !spent) {
        return m;
    }
    const double left = static_cast<double>(n_layers) / static_cast<double>(l + 1) - 1.0;
    if (left <= 0.0) return m;
    for (int i = 1; i < m; ++i) {
        double cost = 0.0;
        for (int j = 0; j < top_k; ++j) {
            const int e = selected[i * top_k + j];
            if (e < 0 || e >= n_experts) continue;
            bool shared = false;
            for (int k = 0; k < i * top_k && !shared; ++k) {
                if (selected[k] == e) shared = true;
            }
            for (int k = i * top_k; k < i * top_k + j && !shared; ++k) {
                if (selected[k] == e) shared = true;
            }
            if (shared) continue;
            cost += (snap_layer[e] & 1u) ? 0.0 : cfg.ram_ms;
        }
        spent[i] += cost;
        if (spent[i] <= 0.0) continue;
        double worth = 0.0;
        double a_pow = 1.0;
        for (int j = 0; j < m; ++j) {
            if (j >= i) worth += a_pow;
            a_pow *= cfg.accept;
        }
        if (spent[i] * left * static_cast<double>(m - i) > cfg.theta * worth * cfg.tok_ms) {
            return i;
        }
    }
    return m;
}

}  // namespace inkd
