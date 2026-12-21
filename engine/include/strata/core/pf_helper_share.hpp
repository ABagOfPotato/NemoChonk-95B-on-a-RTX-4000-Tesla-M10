// include/strata/core/pf_helper_share.hpp - HomeAI patch 0012: the helper GPUs' share of PROMPT READING.
//
// The prompt path already hands experts that few tokens of a chunk route to the CPU pool (the "CPU share", prefill.cpp): their rows are computed
// off the card and uploaded, so their weights never cross the primary card's PCIe link.  With sliced helper caches (STRATA_REMOTE_Q8S) the helper GPUs
// hold a slice of nearly every expert, so they can take part of that share: the prompt path gives them whole experts of the share (with all their
// tokens of the chunk), each helper computes its slice's partial rows, and the host adds the partials into the same pinned rows the CPU share fills.
// A header-only hook, so the prefill library does not link against the engine library that owns the helpers.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace strata::core {

struct PfHelperJob {
    int32_t expert = 0;
    const int32_t* toks = nullptr;   ///< the chunk rows (token indices) this expert is routed by
    int32_t nt = 0;
    float* out = nullptr;            ///< nt rows of n_embd floats, contiguous (pinned host memory)
};

struct PfHelperShare {
    /// Whether the helpers hold (layer, expert).  Empty: no helper share.
    std::function<bool(int64_t layer, int32_t expert)> holds;
    /// Compute the jobs' rows from the chunk's activations x ([T][n_embd] floats on the host).  Blocking.  false + err: nothing usable was written.
    std::function<bool(int64_t layer, const float* x, int64_t T, const PfHelperJob* jobs, int n, std::string& err)> run;
    double frac = 0.0;               ///< STRATA_PF_HELPER_FRAC: the part of the CPU share's rows the helpers take (0 = off)
};

inline PfHelperShare g_pf_helper_share;

}  // namespace strata::core
