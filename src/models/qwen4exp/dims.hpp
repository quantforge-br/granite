// src/models/qwen4exp/dims.hpp - the sizes a session's state follows from, on a card that holds a given share of the
// model: what the session's windows and the prompt path both lay out against.
#pragma once

#include "models/qwen4exp/pack.hpp"

#include "granite/models/qwen4exp/kernels/ple.hpp"
#include "granite/models/qwen4exp/kernels/qsa.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cstdint>

namespace granite::models::qwen4exp {

struct Dims {
    int64_t cells = 0;         // KV cells per layer (whole pages)
    int64_t pooled_rows = 0;   // indexer rows: one per completed block, then the spare
    int64_t max_blocks = 0;    // scored blocks per query
    int64_t cap = 0;           // selected cells per query
    int n_gdn = 0, n_qsa = 0;
    uint64_t gdn_floats = 0;   // one GDN layer's state and conv history
    uint64_t hist_floats = 0;  // the n-gram history
};

/// The sparse attention's shapes of a card that holds `g`: its key/value heads and the query heads that read them.
inline kernels::QsaShapes card_shapes(const Geometry& g) { return kernels::qsa_shapes(kKvHeads / g.n_head_kv); }

inline Dims dims_of(const Geometry& g, int64_t context) {
    const kernels::QsaShapes s = card_shapes(g);
    Dims d;
    d.cells = (context + s.page_size - 1) / s.page_size * s.page_size;
    d.pooled_rows = d.cells / s.idx_block + 2;
    d.max_blocks = d.cells / s.idx_block + 2;
    d.cap = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
    for (int l = 0; l < g.n_layers; ++l) (g.is_qsa(l) ? d.n_qsa : d.n_gdn)++;
    d.gdn_floats = (uint64_t) g.ssm_state * g.ssm_v_heads * g.ssm_state + (uint64_t) g.conv_channels() * (g.ssm_conv - 1);
    d.hist_floats = (uint64_t) NG_HIST * NG_HC_DIM;
    return d;
}

}  // namespace granite::models::qwen4exp
