// include/granite/models/qwen4exp/kernels/dense_w8a8.hpp - the output head of a decode or verify window on int8
// activations: row-scaled int8 rows (W8A8) or int4 groups of 32 (W4A8).
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// The window's activation rows (ncols rows of n_in floats, 16-byte aligned) quantized once to a per-token int8 plane
/// kept for `key` (the q8_1 buffer the head names): a token's scale is its largest magnitude / 127, its codes round
/// once from the floats. n_in a multiple of 64, at most 8192; ncols 1..1024. The plane is allocated on the first call
/// for a (device, key), in relaxed capture mode so that call may come inside a graph capture.
void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream);
/// The bytes of a row-scaled int8 plane of n_out rows of n_in: the codes [n_out][n_in], then n_out FP32 row scales at
/// the next 16-byte boundary.
std::size_t w8a8_plane_bytes(long long n_out, int n_in);
/// The W8A8 head: y[t * n_out + r] = (int dot of row r with column t of the window's int8 plane) * the token's scale *
/// the row's scale, every row and every column of the window (full logits). The integer dot is exact, so a token's
/// logits are the same bits in a window of any width. `plane` 16-byte aligned (w8a8_plane_bytes layout).
void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream);
/// w8a8_head over the plane's first n_rows rows of its n_out, into y[t * ld + r] (ld >= n_rows): one card's part of the
/// logits. The same bits as those rows of w8a8_head.
void w8a8_head_part(const void* plane, int n_in, int n_out, int n_rows, const void* x_q8_1, int ncols, float* y, int64_t ld,
                    void* stream);
/// w8a8_head over the rows ids[0, n_rows) of the plane's n_out. y[t * ld + i] scores row ids[i], with a
/// negative id scoring row 0. Each score has the same bits as that row of w8a8_head.
void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, int64_t ld, void* stream);

/// A draft's frequent prefix, reserved suffix and the strongest recent prediction per remaining group. Row ids
/// refer to the local vocabulary shard until draft_map_tokens maps the selector's list to vocabulary ids.
struct DraftRange {
    int first, rows, prefix, suffix;
    static constexpr int group = 32;
    int size() const { return prefix + suffix + (rows - prefix - suffix + group - 1) / group; }
};
/// With no preceding scores (nt == 0), take the first id of each group. All maps are in vocabulary order.
void draft_row_map(const float* logits, int vocab, int nt, DraftRange range, int32_t* ids, void* stream);
/// Map the top ids in the row_logprobs output through the two concatenated row maps. The second begins at
/// boundary and its local row zero is vocabulary id offset. With a single part boundary is the whole map's length.
void draft_map_tokens(float* lp, int n, int top, const int32_t* ids, int boundary, int offset, void* stream);

/// The bytes of an int4 plane of n_out rows of n_in (both multiples of 32): the codes with the rows in blocks of 32,
/// [n_out / 32][n_in / 32][32 rows][16 bytes] (byte k of a row's group holds value k in its low nibble and value k + 16
/// in its high; code q stands for (q - 8) times the group's scale), then the FP16 group scales [n_out / 32][n_in / 32][32].
std::size_t w4a8_plane_bytes(long long n_out, int n_in);
/// The W4A8 head over the plane's first n_rows rows of its n_out (n_rows a multiple of 32), into y[t * ld + r]
/// (ld >= n_rows): the logit of row r for token t is the token's scale times the sum, over the row's groups in order,
/// of the group's scale times the exact int dot of its 32 codes with the token's (FMA, FP32). A token's logits are the
/// same bits in a window of any width. n_in at most 4096; `plane` 16-byte aligned (w4a8_plane_bytes layout).
void w4a8_head_part(const void* plane, int n_in, int n_out, int n_rows, const void* x_q8_1, int ncols, float* y, int64_t ld,
                    void* stream);

}  // namespace granite::models::qwen4exp::kernels
