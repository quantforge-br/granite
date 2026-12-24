// tests/vision/mmproj_test.cpp - a projector whose shape, offset or alignment points past the file is refused at open.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../core/gguf_fixture.hpp"
#include "granite/vision/mmproj.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("mmproj %-66s -> %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
}

const std::string kName = "v.patch_embd.weight";

std::vector<fixture::Kv> metadata() {
    using namespace fixture;
    std::vector<Kv> kv = {str("general.architecture", "clip"), str("clip.projector_type", "qwen3vl_merger"),
                          i32s("clip.vision.image_mean", {0, 0, 0}), i32s("clip.vision.image_std", {1, 1, 1})};
    for (const char* k : {"image_size", "patch_size", "embedding_length", "feed_forward_length", "block_count",
                          "attention.head_count", "projection_dim"})
        kv.push_back(u32(std::string("clip.vision.") + k, 1));
    return kv;
}

/// The error of opening a projector of one F32[32][2] tensor, whose entry's 8 bytes at `at` (from its first dimension)
/// are `value`.
std::string error_of(size_t at, uint64_t value, const std::vector<fixture::Kv>& kv = metadata()) {
    const auto path = std::filesystem::temp_directory_path() / "granite_mmproj_test.gguf";
    fixture::write(path, kv, {{kName, {32, 2}, 0, 1, {}}});
    std::ifstream in(path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::memcpy(bytes.data() + bytes.find(kName) + kName.size() + 4 + at, &value, sizeof value);
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(bytes.data(), (std::streamsize) bytes.size());
    std::string err;
    {
        granite::vision::Mmproj m;
        granite::core::FileRange range;
        range.path = path.string();
        range.bytes = bytes.size();
        if (m.open(range, err)) err.clear();
    }
    std::filesystem::remove(path);
    std::printf("  %s\n", err.c_str());
    return err;
}

bool has(const std::string& err, const char* words) { return err.find(words) != std::string::npos; }

}  // namespace

int main() {
    constexpr size_t kDim0 = 0, kDim1 = 8, kOffset = 20;
    check(error_of(kDim0, 32).empty(), "a whole projector opens");
    check(has(error_of(kDim0, 0), "bad shape"), "an empty dimension");
    check(has(error_of(kDim0, uint64_t{1} << 63), "bad shape"), "a dimension past the file");
    check(has(error_of(kDim1, uint64_t{1} << 59), "bad shape"), "dimensions whose product wraps");
    check(has(error_of(kOffset, ~uint64_t{0} - 255), "past the end"), "an offset that wraps back into the file");
    for (const uint32_t align : {uint32_t{0}, ~uint32_t{0}}) {
        std::vector<fixture::Kv> kv = metadata();
        kv.push_back(fixture::u32("general.alignment", align));
        check(has(error_of(kDim0, 32, kv), "bad general.alignment"), "an alignment of nothing, or larger than the file");
    }
    std::printf("mmproj: %s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
