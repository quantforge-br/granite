// include/granite/program/base_quality.hpp - a model's quality against a base of llama.cpp's, for the programs that measure
// one model each:
//   TOOL PACK BASE.kld ROWS.f32 [--engram FILE] [--gpu 0,1] [--window N] [--wrong 0] [--prompt N] [--chunks N]
// BASE is what llama-perplexity --kl-divergence-base writes: texts of n_ctx tokens and the log probabilities after each token
// of their second halves. The first half of a text runs as prompts of at most --prompt rows, the rest through the decode path
// in windows of --window rows, each with --wrong more rows of other tokens that the next window drops. ROWS.f32: per scored row
// the next token's NLL, its NLL in the base, KL(base || pack) in nats and whether the likeliest token is the base's, each as
// llama-perplexity computes it.
#pragma once

#include "granite/model/adapter.hpp"

#include <cstdint>

namespace granite::program {

struct BaseQuality {
    const char* tool;        ///< the program's name, for its usage and errors
    int vocab;
    int rows;                ///< the widest decode window
    int prompt;              ///< --prompt's default
    int32_t bos = -1;        ///< written over each text's first token; -1: the text keeps its own
    bool engram = false;     ///< takes --engram FILE
};

/// The program: loads the pack into `model`, which outlives the sessions made here. Ends the process on an error.
int base_quality(int argc, char** argv, const BaseQuality& spec, model::LoadedModel& model);

}  // namespace granite::program
