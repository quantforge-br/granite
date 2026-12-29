// src/models/hy_v4_flash/vision.cpp - see vision.hpp.
#include "models/hy_v4_flash/vision.hpp"

#include "granite/models/hy_v4_flash/geometry.hpp"

#include <algorithm>

namespace granite::models::hy_v4_flash {

bool plan_image(int w, int h, ImagePlan& p, std::string& err) {
    if (w <= 0 || h <= 0) { err = "an empty image"; return false; }
    if (std::max(w, h) / (double) std::min(w, h) > kMaxAspect) {
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + "; the aspect ratio must stay under " +
              std::to_string(kMaxAspect);
        return false;
    }
    const vision::Geometry g = vision_geometry();
    p.canvas = vision::fit_size(w, h, g);
    const int f = g.patch * g.merge;
    p.gx = p.canvas.w / g.patch;
    p.gy = p.canvas.h / g.patch;
    p.ow = p.canvas.w / f;
    p.oh = p.canvas.h / f;
    return true;
}

void image_patches(const vision::Image& src, const ImagePlan& plan, std::vector<float>& patches) {
    std::vector<float> planar;
    vision::normalize_planar(vision::to_canvas(src, plan.canvas), planar);
    vision::patchify(planar, plan.canvas, vision_geometry(), patches);
}

static int32_t last(const RopePos& p) { return std::max({p.t, p.h, p.w}); }
const Pictures::Block* Pictures::before(int64_t cell) const {
    const auto after = std::upper_bound(blocks_.begin(), blocks_.end(), cell, [](int64_t c, const Block& b) { return c < b.cell; });
    return after == blocks_.begin() ? nullptr : &after[-1];
}
int Pictures::count(int64_t cell) const {
    return (int) (std::partition_point(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.cell < cell; }) - blocks_.begin());
}
bool Pictures::holds(int64_t cell) const {
    const Block* const b = before(cell);
    return b && cell < b->end();
}
RopePos Pictures::at(int64_t cell) const {
    const Block* const b = before(cell);
    if (b && cell < b->end()) return b->row((int32_t) (cell - b->cell));
    const int32_t p = b ? last(b->row(b->rows - 1)) + 1 + (int32_t) (cell - b->end()) : (int32_t) cell;
    return {p, p, p};
}
void Pictures::rewind(int64_t cell) {
    while (!blocks_.empty() && blocks_.back().cell >= cell) blocks_.pop_back();
    if (!blocks_.empty()) blocks_.back().rows = (int32_t) std::min<int64_t>(blocks_.back().rows, cell - blocks_.back().cell);
}

int32_t image_pad(const core::Json& meta) {
    const core::Json* const config = meta.get("hf_config");
    const core::Json* const id = config && config->is_object() ? config->get("image_token_id") : nullptr;
    return id && id->u64() < (uint64_t) kVocab ? (int32_t) id->u64() : -1;
}

bool ImageEncoder::open(const core::FileRange& section, int n_embd, std::string& err) {
    if (section.empty()) { err = "the pack has no image encoder (vision/mmproj)"; return false; }
    if (!projector_.open(section, err, kProjector)) return false;
    const vision::Geometry g = vision_geometry();
    if (projector_.hp().proj != n_embd) { err = "the image encoder's rows differ in width from the model's"; return false; }
    if (projector_.hp().patch != g.patch || projector_.hp().merge != g.merge) { err = "the image encoder's patches differ from the preprocessor's"; return false; }
    return ready_ = encoder_.init(projector_, 0, false, false, err);
}
bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid, std::string& err) {
    if (!ready_) { err = "started without --vision"; return false; }
    vision::Image img;
    ImagePlan plan;
    if (!vision::decode_on_white(data, bytes, img, err) || !plan_image(img.w, img.h, plan, err)) return false;
    std::vector<float> patches;
    image_patches(img, plan, patches);
    n_rows = plan.n_rows();
    grid = {plan.ow + 1, plan.oh};
    if (encoder_.encode(patches, plan.canvas, rows) && rows.size() == (size_t) n_rows * projector_.hp().proj) return true;
    err = "the image encoder gave no picture of the size it was asked for";
    return false;
}

}  // namespace granite::models::hy_v4_flash
