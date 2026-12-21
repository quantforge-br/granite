// include/granite/models/muse_glimmer/vision_kernels.hpp - the Muse Glimmer image encoder's kernels: the glue between
// its cuBLAS products (src/models/muse_glimmer/vision.cpp). BF16 values are their bits as uint16_t, rows are row-major
// [rows][width] and every pointer device memory. A row's result never depends on the other rows of its call. `stream`
// may be null.
#pragma once

#include <cstdint>

namespace granite::models::muse_glimmer {

/// ggml's types of a projector tensor the encoder reads.
constexpr int kGgmlF32 = 0, kGgmlF16 = 1, kGgmlQ4_1 = 3, kGgmlQ8_0 = 8, kGgmlBf16 = 30;
/// A tensor's bytes of `n` values of ggml type `type`.
int64_t v_type_bytes(int type, int64_t n);

/// `n` values of a projector tensor (ggml type `type`, its blocks of 32 for Q4_1 and Q8_0) to BF16, rounded to nearest
/// even: a Q4_1 value is fp32 d * q, then + m, a Q8_0 value d * q, as the release dequantizes its weights.
void v_to_bf16(const void* src, int type, int64_t n, uint16_t* out, void* stream);

/// The patch rows of a planar picture [3][gy * patch][gx * patch], BF16 [gx * gy][2 * 3 * patch * patch], patches in
/// raster order: a patch's values by (channel, row, column), twice (the picture as both temporal slices).
void v_patches(const float* planar, int gx, int gy, int patch, uint16_t* out, void* stream);

/// x[r] += the [side][side] position table (fp32 [side * side][width]) resampled to patch r of a gx x gy grid in raster
/// order: bilinear, half-pixel centres, taps outside the table weigh nothing, and the grid read with its sides swapped
/// (raster index r is row r / gy, column r % gy of a gy-wide grid of gx rows), as the release's resample reads it.
void v_pos_embed(float* x, const float* table, int side, int gx, int gy, int width, void* stream);

/// LayerNorm of rows: out[r] = (x[from[r]] - mean) / sqrt(var + eps) * w + b (from null: x[r]), fp32 or BF16 out.
void v_layernorm(const float* x, const int32_t* from, const float* w, const float* b, int rows, int width, float eps,
                 float* out, void* stream);
void v_layernorm_bf16(const float* x, const int32_t* from, const float* w, const float* b, int rows, int width, float eps,
                      uint16_t* out, void* stream);

/// The attention's inputs of qkv's fp32 rows [rows][3 * heads * hd] (q's columns, k's, v's) plus `bias` [3 * heads * hd]:
/// q, k, v BF16 [rows][heads * hd], q's and k's heads turned by the axial rotation of row r's position pos[r] = (x, y):
/// pair (2j, 2j + 1) by x * inv_freq[j] for j < hd / 4, else by y * inv_freq[j - hd / 4] (the projector's interleaved
/// rows of the release's half-split ones).
void v_qkv_rope(const float* qkv, const float* bias, const int32_t* pos, const float* inv_freq, int rows, int heads, int hd,
                uint16_t* q, uint16_t* k, uint16_t* v, void* stream);

/// p[r] = softmax(s[r]) in BF16, `n` values a row.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);

/// x[r][i] += b[i].
void v_add_bias(float* x, const float* b, int rows, int width, void* stream);

/// out = BF16 of gelu(x + b), the exact (erf) GELU; b may be null.
void v_gelu_bf16(const float* x, const float* b, int rows, int width, uint16_t* out, void* stream);

/// The 2x2 pixel shuffle of BF16 rows x [gx * gy][width] in raster order: out[o][c * 4 + s] = x[(2 oy + sy) * gx + 2 ox +
/// sx][c], s = 2 sy + sx, o = oy * gx / 2 + ox.
void v_shuffle(const uint16_t* x, int gx, int gy, int width, uint16_t* out, void* stream);

/// out[r] = x[r] / sqrt(mean(x[r]^2) + eps), no gain; out may be x.
void v_rms(const float* x, int rows, int width, float eps, float* out, void* stream);

}  // namespace granite::models::muse_glimmer
