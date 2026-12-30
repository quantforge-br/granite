// Nemotron Cascade 3's quality against a base of llama.cpp's (docs/precision/nemotron_h.md): the texts and the
// figures of granite/program/base_quality.hpp. A row's bits do not depend on the windows, only on how the
// first half was cut into prompts: the attention adds a prompt's positions in an order that goes with its rows.
#include "granite/program/base_quality.hpp"
#include "models/nemotron_h/model.hpp"

int main(int argc, char** argv) {
    using namespace granite::models::nemotron_h;
    NemotronModel model;
    return granite::program::base_quality(argc, argv, {.tool = "nemotron_h_quality", .vocab = kVocab, .rows = kRows, .prompt = 2 * kChunk, .bos = 1}, model);
}
