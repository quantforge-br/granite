// include/granite/models/inkling2/iq_dense.hpp - a decode window's dense products over a GGUF's own 4 to 8 bit rows.
//
// The rows are put into tiles of 16 (iq_tile_pack.hpp) in place once they have landed. One launch runs every part of a
// product, each with its own type, input and output, so the card reads a layer's bits as the file has them instead of
// their Q8_0 rounding. An output is a function of its row and its own input column: the same bits at any window width.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::inkling2 {

constexpr int kMaxDenseParts = 8;
constexpr int kDenseTile = 16;   ///< rows of a tile

/// Whether rows of kWidth values of `ggml_type` run here: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS.
bool dense_supported(int ggml_type) noexcept;
/// Bytes of a row (0 for a type that does not run here).
size_t dense_row_bytes(int ggml_type) noexcept;
/// Bytes of `rows` rows in tiles.
inline size_t dense_bytes(int ggml_type, int64_t rows) noexcept {
    return (size_t) ((rows + kDenseTile - 1) / kDenseTile * kDenseTile) * dense_row_bytes(ggml_type);
}

struct DensePart {
    int type = -1;
    int rows = 0;                 ///< written; the tiles hold them rounded up to 16
    const uint8_t* w = nullptr;   ///< its tiles
    const void* x = nullptr;      ///< q8_1 rows, one a token
    float* y = nullptr;           ///< [ncols][ld]
    int ld = 0;
};
struct DenseCall {
    DensePart part[kMaxDenseParts];
    int n = 0;
};

/// `rows` rows at `w` (dense_bytes of them: past the last, zeros) into tiles, in place.
void tile_dense(int ggml_type, uint8_t* w, int64_t rows, void* stream);
/// The parts' products for `ncols` tokens (1 to 8).
void dense_rows(const DenseCall& c, int ncols, void* stream);

}  // namespace granite::models::inkling2
