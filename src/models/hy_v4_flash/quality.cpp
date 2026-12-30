// Hy4.1-flash's quality against a base of llama.cpp's (docs/precision/hy_v4_flash.md): the texts and the
// figures of granite/program/base_quality.hpp. A row's bits do not depend on the windows.
#include "granite/program/base_quality.hpp"
#include "models/hy_v4_flash/model.hpp"

int main(int argc, char** argv) {
    using namespace granite::models::hy_v4_flash;
    HyModel model;
    return granite::program::base_quality(argc, argv, {.tool = "hy_v4_flash_quality", .vocab = kVocab, .rows = kRows, .prompt = 2 * kChunk, .engram = true}, model);
}
