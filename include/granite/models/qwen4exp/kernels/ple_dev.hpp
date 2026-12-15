// include/granite/models/qwen4exp/kernels/ple_dev.hpp - a window's PLE rows gathered on the GPU.
//
// Hash and decode on the device. Both cards read the same rows, either directly, across the peer link,
// or from the mapped host suffix. The result is bitwise the host gather's.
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
    const uint8_t* rows = nullptr;     ///< mapped host rows after the two card ranges
    uint64_t n_rows = 0;
    int row_bytes = PLE_ROW_BYTES;
    PleConsts consts{};
    const uint8_t* card[2] = {};       ///< equal, consecutive ranges starting at row zero
    uint64_t per_card = 0;
};

/// Initialize a device gather from mapped host rows. Returns false with `why` if the mapping is unusable.
bool ple_dev_get(const PleHostView& v, const PleConsts& consts, PleDev& out, std::string& why);

/// The rows of T tokens into `out` (T x 16 x PLE_HEAD_DIM floats, head-slowest per token, as PleTable::gather_rows).
/// `tokens` (device) are the window's ids; token t's predecessors are prev2 (mapped host memory, oldest first, read when
/// the kernel runs) followed by tokens[0 .. t).  An out-of-range row reads as zeros.
void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream);

}  // namespace granite::models::qwen4exp
