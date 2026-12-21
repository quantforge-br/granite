// src/models/qwen4exp/vision_encoder.hpp - the image encoder (--vision) on the model's first card, as granite-vision
// runs it: the Qwen3-VL tower and merger of a qwen3vl_merger projector, fed the shared preprocessor's patches.
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/model/adapter.hpp"
#include "granite/vision/encoder_cuda.hpp"
#include "granite/vision/preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {

/// The projector (the pack's `vision/mmproj` section or --mmproj) staged once in page-locked RAM. It holds no VRAM at
/// rest: a request's pictures get one device region sized for the largest picture (the weights and the work buffers),
/// which the model keeps free on the first card, and `release` gives it back.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the projector, makes the stream and product handle on the current card, and encodes one picture of the
    /// largest size in a region of its own (the product library loads its kernels on first use): call before the
    /// context is sized.
    bool stage(const core::FileRange& projector, int n_embd, std::string& err);
    bool staged() const { return enc_ != nullptr; }
    size_t weights_bytes() const;
    /// The device bytes of the region a request's pictures take.
    size_t region_bytes() const;

    /// A picture file's rows [nx * ny][n_embd] and its grid of merged tokens; opens the region when none is open.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid,
                std::string& err);
    /// A picture's [n][768] or a two-frame video group's [n][1536] patch rows of a w x h canvas to n / 4 rows.
    bool encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows, std::string& err);
    /// The region goes back to the driver.
    void release();

private:
    bool open(std::string& err);
    bool run(const std::vector<float>& patches, vision::Size canvas, std::vector<float>& rows, std::string& err);

    std::unique_ptr<vision::CudaEncoder> enc_;
    vision::Geometry geo_;   ///< granite-vision's preprocessing: its default token budget
    void* region_ = nullptr;
};

}  // namespace granite::models::qwen4exp
