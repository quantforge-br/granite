// src/models/muse_glimmer/vision.hpp - Muse Glimmer image input: the release's preprocessing and its image encoder, read
// from a projector GGUF in llama.cpp's `muse-glimmer-1.5` layout (the pack's vision/mmproj section or --mmproj).
//
// A picture is resized (Pillow's Lanczos) to the whole 28-pixel cells closest to its aspect ratio within 4096 cells and
// normalised with the file's mean and std; each 14-pixel patch is read twice, as the two temporal slices of the
// release's patch embedding. The encoder adds the learned position table resampled to the grid, then runs 50 layers of
// pre-norm attention with an axial 2D rotation over windows of 32x32 patches (every fourth layer and the last over the
// whole picture), and folds each 2x2 block of patches into one row (pixel shuffle). The adapter's two GELU layers, the
// projection to the text model's width and a norm without gain make a picture's rows: one a 2x2 block in raster order,
// each standing in for an image token's embedding.
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/vision/preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::muse_glimmer {

constexpr int kPatch = 14;              ///< pixels a patch spans
constexpr int kMaxImageTokens = 4096;   ///< the release's cap on a picture's rows (2x2 blocks of patches)

/// A picture's patch grid: gx across, gy down, both even.
struct ImagePlan {
    int gx = 0, gy = 0;
    int patches() const { return gx * gy; }
    int rows() const { return gx * gy / 4; }
    int w() const { return gx * kPatch; }
    int h() const { return gy * kPatch; }
};

/// The release's grid for a w x h picture: the whole 28-pixel cells whose aspect ratio is closest to the picture's,
/// within `max_tokens` cells.
ImagePlan plan_image(int w, int h, int max_tokens = kMaxImageTokens);
/// The picture as planar float [3][h][w] at the plan's size: Pillow's Lanczos resample, then (v - 255 mean) / (255 std).
void preprocess(const vision::Image& src, const ImagePlan& p, const float mean[3], const float std[3], std::vector<float>& planar);
/// A transparent picture over white, as Pillow's alpha_composite onto an opaque white picture.
void over_white(vision::Image& img, const std::vector<uint8_t>& alpha);
/// The windows of `win` x `win` patches of a gx x gy grid, in raster order, each's patches in raster order: order[i] is the
/// raster index of the i-th patch in that order, spans the windows' lengths.
void window_order(int gx, int gy, int win, std::vector<int32_t>& order, std::vector<int>& spans);

/// --vision: the projector's weights staged in page-locked RAM once (the layers' matrices as the file stores them, the
/// rest in the form the card reads); an encode streams a layer at a time through the card, widening its matrices to BF16
/// there, and holds its work buffers until release().
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Reads the projector at `projector` on the current card. `text_width` and `text_eps` are the text model's width and
    /// norm epsilon; `dump`, a directory the encoder writes its taps to (diagnostic; empty: none).
    bool stage(const core::FileRange& projector, int text_width, float text_eps, const std::string& dump, std::string& err);
    bool staged() const { return impl_ != nullptr; }
    uint64_t weights_bytes() const;
    /// The device bytes an encode of the largest picture holds.
    uint64_t region_bytes() const;

    /// A picture file's rows [n_rows][text width].
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err);
    /// The rows of a planar picture at a plan's size ([p.rows()][text width], 2x2 blocks in raster order).
    bool run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& rows, std::string& err);
    /// Gives the work buffers back to the card.
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace granite::models::muse_glimmer
