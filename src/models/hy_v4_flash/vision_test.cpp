// src/models/hy_v4_flash/vision_test.cpp - the canvas of a picture against the processor's smart_resize, and the rotary
// positions of a text with pictures against the release's get_rope_index: values that transformers' hy_v4_vl gave on the same
// sizes and token runs (900 is a picture's pad, 5 text).
#include "models/hy_v4_flash/vision.hpp"

#include "granite/vision/encoder_cpu.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace hy4 = granite::models::hy_v4_flash;
using namespace granite;

namespace {

// One run of ids: 900 a picture's pad, 5 text; `grids` the pictures' patch grids (rows, columns) as the processor reports
// them. The positions as (t, h, w) per token.
struct RopeCase {
    const char* name;
    std::vector<int64_t> ids;
    std::vector<int32_t> want;
    std::vector<std::pair<int, int>> grids;
};

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-44s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    // the processor's bounds: a tiny picture grows to 4 tokens, a huge one shrinks to at most 4,096
    const vision::Geometry g = hy4::vision_geometry();
    const vision::Size small = vision::fit_size(10, 10, g), big = vision::fit_size(8000, 6000, g);
    check(small.w * small.h >= 4 * 32 * 32 && small.w % 32 == 0 && small.h % 32 == 0, "small picture: at least 4 tokens");
    check((int64_t) big.w * big.h <= 4096ll * 32 * 32 && big.w % 32 == 0 && big.h % 32 == 0, "large picture: at most 4096 tokens");

    // the processor's canvas (smart_resize, factor 32) for pictures of many shapes; a ratio over 200 is refused
    struct Canvas { int w, h, ow, oh; };
    const Canvas canvases[] = {
        {1280, 720, 1280, 704}, {720, 1280, 704, 1280}, {1920, 1080, 1920, 1088}, {3840, 2160, 2720, 1536},
        {4096, 4096, 2048, 2048}, {2048, 2048, 2048, 2048}, {2049, 2047, 2048, 2048}, {10, 10, 64, 64}, {1, 1, 64, 64},
        {5, 3000, 0, 0}, {15, 3000, 32, 928}, {3000, 15, 928, 32}, {16, 16, 64, 64}, {31, 33, 64, 96}, {48, 48, 64, 64},
        {100, 100, 96, 96}, {512, 512, 512, 512}, {7680, 4320, 2720, 1536}, {8000, 6000, 2336, 1760}, {640, 480, 640, 480},
        {333, 555, 320, 544}, {1000, 10, 640, 32}, {5000, 25, 4992, 32}, {33, 6600, 32, 6592}, {63, 63, 64, 64},
        {64, 63, 64, 64}, {45, 45, 64, 64}, {1024, 1, 0, 0}, {8192, 41, 8192, 32}, {8192, 40, 0, 0}, {5110, 2100, 3168, 1312},
        {2945, 5664, 1472, 2816}, {5349, 4350, 2240, 1824}, {245, 3822, 256, 3808}, {2048, 5324, 1248, 3296},
        {432, 1292, 448, 1280}, {935, 3053, 928, 3040}, {3850, 2027, 2816, 1472}, {3127, 4462, 1696, 2432},
        {843, 4709, 832, 4704}, {2050, 115, 2048, 128}, {5997, 1783, 3744, 1088}, {3351, 2297, 2464, 1664},
        {1499, 3198, 1376, 2976},
    };
    for (const Canvas& c : canvases) {
        hy4::ImagePlan p;
        std::string err;
        const bool ok = hy4::plan_image(c.w, c.h, p, err);
        const bool want_ok = c.ow > 0;
        const bool same = ok == want_ok && (!ok || (p.canvas.w == c.ow && p.canvas.h == c.oh && p.gx == c.ow / 16 &&
                                                     p.gy == c.oh / 16 && p.n_rows() == (c.oh / 32) * (c.ow / 32 + 1)));
        if (!same) std::printf("  %d x %d -> %d x %d, the processor says %d x %d\n", c.w, c.h, ok ? p.canvas.w : 0, ok ? p.canvas.h : 0, c.ow, c.oh);
        failures += !same;
    }
    std::printf("%-44s %s\n", "canvas grid against smart_resize", failures ? "FAIL" : "ok");

    // the position table under a grid: torch's upsample_bilinear2d by (size + 0.1) / 128 on a card
    {
        const auto tap = [&](int size, bool kept, int i, int i0, int i1, float d) {
            const vision::TableTap t = vision::table_tap(size, 128, kept, i);
            return t.i0 == i0 && t.i1 == i1 && std::fabs(t.d - d) < 2e-5f;
        };
        check(tap(128, true, 127, 127, 127, 0.0f), "position table: a grid of its size");
        check(tap(128, false, 0, 0, 1, 0.0f) && tap(128, false, 64, 63, 64, 0.94965f) && tap(128, false, 127, 126, 127, 0.90047f), "position table: one side of its size");
        check(tap(40, false, 0, 1, 2, 0.09601f) && tap(40, false, 39, 125, 126, 0.58479f), "position table: a smaller side");
    }

    // the positions of a session's cells, one at a time
    const std::vector<RopeCase> ropes = {
        {"1 image 2x3", {5,5,5,900,900,900,900,900,900,900,900,5,5,5,5},
         {0,0,0,1,1,1,2,2,2,3,3,3,3,3,4,3,3,5,3,3,6,3,4,3,3,4,4,3,4,5,3,4,6,7,7,7,8,8,8,9,9,9,10,10,10}, {{4, 6}}},
        {"2 images, 3x2 then 1x4", {5,5,900,900,900,900,900,900,900,900,900,5,5,5,900,900,900,900,900,5,5},
         {0,0,0,1,1,1,2,2,2,2,2,3,2,2,4,2,3,2,2,3,3,2,3,4,2,4,2,2,4,3,2,4,4,5,5,5,6,6,6,7,7,7,8,8,8,8,8,9,8,8,10,8,8,11,8,8,12,13,13,13,14,14,14},
         {{6, 4}, {2, 8}}},
        {"wide 1x6", {5,900,900,900,900,900,900,900,5,5},
         {0,0,0,1,1,1,1,1,2,1,1,3,1,1,4,1,1,5,1,1,6,1,1,7,8,8,8,9,9,9}, {{2, 12}}},
        {"tall 6x1", {5,900,900,900,900,900,900,900,900,900,900,900,900,5,5},
         {0,0,0,1,1,1,1,1,2,1,2,1,1,2,2,1,3,1,1,3,2,1,4,1,1,4,2,1,5,1,1,5,2,1,6,1,1,6,2,7,7,7,8,8,8}, {{12, 2}}},
        {"image first", {900,900,900,900,900,900,5,5,5},
         {0,0,0,0,0,1,0,0,2,0,1,0,0,1,1,0,1,2,3,3,3,4,4,4,5,5,5}, {{4, 4}}},
    };
    for (const RopeCase& c : ropes) {
        const int64_t n = (int64_t) c.ids.size();
        hy4::Pictures pictures;
        std::vector<int32_t> got;
        size_t k = 0;
        for (int64_t i = 0; i < n; ++i)
            if (c.ids[(size_t) i] == 900 && !pictures.holds(i)) {
                const int columns = c.grids[k].second / 2 + 1;
                pictures.add(i, c.grids[k++].first / 2 * columns, columns);
            }
        for (int64_t i = 0; i < n; ++i) { const hy4::RopePos r = pictures.at(i); got.insert(got.end(), {r.t, r.h, r.w}); }
        check(got == c.want && k == c.grids.size(), (std::string("positions: ") + c.name).c_str());
    }
    // going back: into the text before a picture, and into the picture, whose rows before the cell stay
    {
        hy4::Pictures p;
        p.add(3, 8, 4);
        check(p.at(11).t == 7 && p.shift(11) == -4 && p.shift(40) == -4 && p.shift(2) == 0, "positions: the text after a 2x3 picture");
        check(p.holds(3) && p.holds(10) && !p.holds(2) && !p.holds(11), "positions: a picture's own cells");
        check(p.count(3) == 0 && p.count(4) == 1 && p.count(40) == 1, "positions: the pictures before a cell");
        hy4::Pictures inside = p;
        inside.rewind(8);
        check(inside.holds(7) && !inside.holds(8) && inside.at(7).h == 4 && inside.at(8).t == 5, "positions: back into a picture");
        p.rewind(3);
        check(p.blocks().empty() && p.at(3).t == 3, "positions: back to before the picture");
    }

    return failures ? 1 : 0;
}
