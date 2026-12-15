// include/granite/models/qwen4exp/kernels/ple_dev.hpp - a window's PLE rows gathered on the GPU from the table pinned in
// RAM.
//
// The hash (ngram_rows) and the row decode (PleTable::read_row) run on the device, reading the table through its
// mapped registration, so a window's PLE input needs no host step once its tokens are on the device.  The result is
// bitwise the host gather's.
#pragma once

#include "granite/models/qwen4exp/kernels/ple.hpp"

#include <cstdint>
#include <string>

namespace granite::models::qwen4exp {

/// What a device gather needs of a table held in host memory (PleTable::host_view).
struct PleHostView {
    const uint8_t* data = nullptr;     ///< row r at data + r * row_bytes
    const uint8_t* device = nullptr;   ///< `data` as a card reads it: the table's mapped registration, or null
    uint64_t n_rows = 0;
    int row_bytes = PLE_ROW_BYTES;
};

struct PleDev {
    const uint8_t* rows = nullptr;     ///< the embedding table, device-visible
    uint64_t n_rows = 0;
    int row_bytes = PLE_ROW_BYTES;
    PleConsts consts{};
};

/// The device gather of a table pinned with a mapped alias.  False with `why` when the table has none (not pinned, or
/// its pin was refused): the host gather then stays.
bool ple_dev_get(const PleHostView& v, const PleConsts& consts, PleDev& out, std::string& why);

/// The rows of T tokens into `out` (T x 16 x PLE_HEAD_DIM floats, head-slowest per token, as PleTable::gather_rows).
/// `tokens` (device) are the window's ids; token t's predecessors are prev2 (mapped host memory, oldest first, read when
/// the kernel runs) followed by tokens[0 .. t).  An out-of-range row reads as zeros.
void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream);

}  // namespace granite::models::qwen4exp
