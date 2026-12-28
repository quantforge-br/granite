// src/models/hy_v4_flash/vision.hpp - Hy4.1-flash image input: what the processor asks of the shared preprocessing (canvas bounds,
// bicubic), the token layout of a picture, its rotary positions, and the encoder that the session drives.
//
// A picture becomes one block of embedding rows in the text model's width:
//   <image_start> ( [merged patch] * ow  [newline] ) * oh <image_end>
// The prompt holds the pad token once per row of the block (oh * (ow + 1) of them, the newline slots included) between the
// start and end tokens; the rows replace the pad tokens' embeddings. Positions are 3-D (t, h, w) with the interleaved
// sections [12, 10, 10] over the 32 rotated pairs of a head: a picture's rows take (p, p + row, p + column) with the
// newline in column ow, and the text after it continues at p + max(oh, ow + 1).
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/hy_v4_flash/geometry.hpp"
#include "granite/vision/encoder_cpu.hpp"
#include "granite/vision/mmproj.hpp"
#include "granite/vision/preprocess.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace granite::models::hy_v4_flash {

/// 16-pixel patches merged 2 x 2; the processor's min_pixels 4,096 and max_pixels 4,194,304 are 4 and 4,096 merged tokens.
inline vision::Geometry vision_geometry() {
    vision::Geometry g;
    g.patch = 16;
    g.merge = 2;
    g.min_tokens = 4;
    g.max_tokens = 4096;
    return g;
}

/// The projector's name in the pack's `vision/mmproj` section.
inline constexpr const char* kProjector = "hy_v4_flash";

/// The processor's smart_resize refuses a picture more than 200 times longer than wide.
inline constexpr int kMaxAspect = 200;

/// A picture's canvas and the block of rows it becomes.
struct ImagePlan {
    vision::Size canvas;      ///< pixels, multiples of 32
    int gx = 0, gy = 0;       ///< the patch grid
    int ow = 0, oh = 0;       ///< merged tokens across and down
    int n_rows() const { return oh * (ow + 1); }   ///< the block: a newline row after each line
    int n_merged() const { return ow * oh; }
};

/// The canvas of a w x h picture (smart_resize: within [4, 4096] merged tokens, aspect kept to the 32-pixel grid) and its
/// grid. False with `err` for an empty picture or an aspect ratio over kMaxAspect.
bool plan_image(int w, int h, ImagePlan& p, std::string& err);

/// The patch rows [n_patches][768] in merge order: the picture resized to the canvas with Pillow's bicubic (transformers'
/// processor and the original it follows leave the configured `resample: 1`, Lanczos, unused), scaled to [-1, 1], cut into
/// 16 x 16 patches.
void image_patches(const vision::Image& src, const ImagePlan& plan, std::vector<float>& patches);

/// The pictures of a conversation and, from them, the rotary position of each of its cells. The text's positions follow one another;
/// after a picture they go on past the largest of its last row's.
class Pictures {
public:
    static constexpr int kMost = 1024;
    /// A picture's cells and its columns, the newline's among them; its rows' positions start at `place`.
    struct Block {
        int64_t cell = 0;
        int32_t rows = 0, columns = 1, place = 0;
        RopePos row(int32_t j) const { return {place, place + j / columns, place + j % columns}; }
        int64_t end() const { return cell + rows; }
    };
    RopePos at(int64_t cell) const;
    /// What a text cell's position is ahead of the cell, for all cells from `cell` to the next picture.
    int32_t shift(int64_t cell) const { return (int32_t) (at(cell).t - cell); }
    /// Whether the cell is a picture's.
    bool holds(int64_t cell) const;
    /// A picture from `cell` on, after everything there is.
    void add(int64_t cell, int rows, int columns) { blocks_.push_back({cell, rows, columns, at(cell).t}); }
    /// How many pictures start before the cell.
    int count(int64_t cell) const;
    /// Forgets the cells from `cell` on.
    void rewind(int64_t cell);
    const std::vector<Block>& blocks() const { return blocks_; }
    void set(const Block* blocks, int n) { blocks_.assign(blocks, blocks + n); }

private:
    const Block* before(int64_t cell) const;   // the last one that starts at `cell` or before it
    std::vector<Block> blocks_;                // in the order of their cells
};

/// The picture's pad token by the pack's `meta`; -1 when it names none.
int32_t image_pad(const core::Json& meta);

/// The image encoder, on the CPU: its weights stay in host memory, and the cards hold nothing of it.
class ImageEncoder {
public:
    /// The projector of a pack (`vision/mmproj`), whose rows are n_embd wide.
    bool open(const core::FileRange& section, int n_embd, std::string& err);
    explicit operator bool() const { return ready_; }
    /// A picture file's block of rows [n_rows][n_embd]; `grid`: its columns, the newline's among them, and its lines.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid, std::string& err);

private:
    vision::Mmproj projector_;
    vision::CpuEncoder encoder_;
    bool ready_ = false;
};

}  // namespace granite::models::hy_v4_flash
