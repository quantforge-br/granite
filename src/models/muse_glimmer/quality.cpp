// Muse Glimmer's quality against a base of llama.cpp's (docs/precision/muse_glimmer.md): the texts and the
// figures of granite/program/base_quality.hpp. A row's bits do not depend on the windows, only on how the
// first half was cut into prompts: the attention adds a prompt's positions in an order that goes with its rows.
#include "granite/program/base_quality.hpp"
#include "models/muse_glimmer/model.hpp"

int main(int argc, char** argv) {
    using namespace granite::models::muse_glimmer;
    MuseModel model{EditOptions{}};
    return granite::program::base_quality(argc, argv, {.tool = "muse_glimmer_quality", .vocab = 202048, .rows = kRows, .prompt = kChunk, .bos = 200000}, model);
}
