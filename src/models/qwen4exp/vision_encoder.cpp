// src/models/qwen4exp/vision_encoder.cpp - see vision_encoder.hpp.
#include "models/qwen4exp/vision_encoder.hpp"

#include "granite/vision/mmproj.hpp"

#include <cuda_runtime.h>

namespace granite::models::qwen4exp {

namespace {
constexpr const char* kProjector = "qwen3vl_merger";
}  // namespace

ImageEncoder::ImageEncoder() = default;

ImageEncoder::~ImageEncoder() { release(); }

size_t ImageEncoder::weights_bytes() const { return enc_ ? enc_->weights_bytes() : 0; }

size_t ImageEncoder::region_bytes() const { return enc_ ? enc_->arena_bytes(geo_.max_tokens) : 0; }

bool ImageEncoder::stage(const core::FileRange& projector, int n_embd, std::string& err) {
    if (projector.empty()) {
        err = "--vision needs a vision projector: the model file has none (vision/mmproj); --mmproj FILE gives one";
        return false;
    }
    vision::Mmproj mp;
    auto e = std::make_unique<vision::CudaEncoder>();
    if (!mp.open(projector, err, kProjector)) return false;
    if (mp.hp().proj != n_embd) {
        err = "the vision projector's width (" + std::to_string(mp.hp().proj) + ") differs from the model's (" + std::to_string(n_embd) + ")";
        return false;
    }
    if (mp.hp().patch != geo_.patch || mp.hp().merge != geo_.merge) {
        err = "the vision projector reads " + std::to_string(mp.hp().patch) + "-pixel patches merged " + std::to_string(mp.hp().merge) +
              " by " + std::to_string(mp.hp().merge) + ", not the preprocessor's " + std::to_string(geo_.patch) + " and " +
              std::to_string(geo_.merge);
        return false;
    }
    if (!e->stage(mp, true, err) || !e->create(err)) return false;
    mp.release();
    enc_ = std::move(e);
    // the warm-up: granite-vision's, a gray picture at the largest size, in a region freed before the context is sized
    const vision::Image gray{2048, 2048, std::vector<uint8_t>((size_t) 2048 * 2048 * 3, 128)};
    const vision::Size sz = vision::fit_size(gray.w, gray.h, geo_);
    std::vector<float> planar, patches, rows;
    vision::normalize_planar(vision::to_canvas(gray, sz), planar);
    vision::patchify(planar, sz, geo_, patches);
    const bool ok = run(patches, sz, rows, err);
    release();
    if (!ok) enc_.reset();
    return ok;
}

bool ImageEncoder::open(std::string& err) {
    if (region_) return true;
    const size_t bytes = region_bytes();
    if (cudaMalloc(&region_, bytes) != cudaSuccess) {
        cudaGetLastError();
        region_ = nullptr;
        err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB)";
        return false;
    }
    if (!enc_->attach(region_, bytes, geo_.max_tokens, err)) {
        release();
        return false;
    }
    return true;
}

void ImageEncoder::release() {
    if (!region_) return;
    enc_->detach();
    cudaFree(region_);
    region_ = nullptr;
}

bool ImageEncoder::run(const std::vector<float>& patches, vision::Size canvas, std::vector<float>& rows, std::string& err) {
    if (!open(err)) return false;
    if (!enc_->encode(patches, canvas, rows)) {
        err = "the vision encoder failed: " + enc_->last_error();
        return false;
    }
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid,
                          std::string& err) {
    if (!enc_) { err = "started without --vision"; return false; }
    vision::Image img;
    if (!vision::decode_on_white(data, bytes, img, err)) return false;
    if (!vision::aspect_fits(img.w, img.h)) {
        err = "the image is " + std::to_string(img.w) + "x" + std::to_string(img.h) + "; one side may be at most 200 times the other";
        return false;
    }
    const vision::Size sz = vision::fit_size(img.w, img.h, geo_);
    std::vector<float> planar, patches;
    vision::normalize_planar(vision::to_canvas(img, sz), planar);
    vision::patchify(planar, sz, geo_, patches);
    if (!run(patches, sz, rows, err)) return false;
    const int side = geo_.patch * geo_.merge;
    grid = {sz.w / side, sz.h / side};
    n_rows = grid.nx * grid.ny;
    return true;
}

bool ImageEncoder::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows, std::string& err) {
    if (!enc_) { err = "started without --vision"; return false; }
    return run(patches, vision::Size{w, h}, rows, err);
}

}  // namespace granite::models::qwen4exp
