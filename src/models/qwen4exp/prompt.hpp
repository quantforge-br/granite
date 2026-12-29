// src/models/qwen4exp/prompt.hpp - the prompt path of a Qwen4-35B-A3B session: a chunk per call, every
// layer over all of them at once, into the session's state. The state it leaves is what decode windows over the same
// rows leave, to the rounding of the products (int8 rows a token instead of q8_1 blocks, the GDN's chunked recurrence on
// the tensor cores), so prompt chunks and decode windows continue each other.
//
// A chunk runs layer by layer on every card. Each half's output is the card's part of the rows. With two cards each
// card reads the hyper-connections of its own half of the rows (every row before the n-gram embedding's layer), the
// rows' inputs cross before the mixer or the feed-forward, and each card adds the other's parts of its own rows (peer
// copies on its copy stream). Parts and inputs cross, and are kept, as FP16. A chunk of 1,024 rows or more runs each half
// as two slices in row order, so one slice's copies cross while the other slice is read or computed.
// The routed experts run as int8 tensor-core products over the chunk's (row, expert) pairs sorted by expert
// (kernels/gsq_prompt.hpp); the dense matrices on
// the int8 tensor cores (i8_gemm.hpp), the BF16 ones on the FP16 tensor cores (f16_gemm.hpp). The drafter takes the
// chunk's last rows (as many as its window reads), committed a window's rows at a time.
#pragma once

#include "models/qwen4exp/model.hpp"
#include "models/qwen4exp/basin_layout.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace granite::models::qwen4exp {

class Dflash2Hook;

// TP2 groups complete chunks. A tail and the image path use the basic size
// to keep the recurrent and attention reductions at their original boundaries.
constexpr int kPromptChunk = 2048;
constexpr int prompt_capacity(int cards) { return cards == 2 ? 4 * kPromptChunk : kPromptChunk; }

/// A session's state on one card, as the prompt path reads and writes it.
struct PromptCard {
    KvHistory kv;
    void* stream = nullptr;
    float* gdn = nullptr;                   ///< [n_gdn][gdn_floats]
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    float* ple_hist = nullptr;
};

/// What a read writes into: each card's state, and the drafter (null without one).
struct PromptTarget {
    PromptCard card[2];
    const float* image = nullptr;  ///< host rows replacing the pad embeddings
    int32_t* block_start = nullptr;  ///< first token of the unfinished four-token indexer block
    int offset = 0, image_width = 0, image_row = 0;
    bool edit = true;              ///< the rows take the residual edit
    Dflash2Hook* drafter = nullptr;
    /// The drafter takes only the rows at this position and after: the ones its window still reads once the request's
    /// last row is read.
    int64_t draft_from = 0;
};

class PromptPath {
public:
    virtual ~PromptPath() = default;
    /// Takes the BF16 matrices into the form its products read, once the pack's weights are on the cards. False with `err`
    /// set when a card failed.
    virtual bool weights(std::string& err) = 0;
    /// Reads 1 .. kPromptChunk tokens or a complete TP2 group at pos into t's state on its streams. prev: the two tokens
    /// before pos, oldest first. One read at a time; it has synced when it returns. Throws std::runtime_error.
    virtual void read(const PromptTarget& t, const int32_t* tokens, int rows, int64_t pos, const int32_t prev[2]) = 0;
};

/// The prompt path every session of `m` shares (each card's scratch for a chunk at m's context); null with `err` set when
/// the build or the pack has no prompt path for it.
std::unique_ptr<PromptPath> make_prompt(QwenModel& m, std::string& err);
/// The device bytes of the prompt path on card `card` (one for every session); 0 when m has none.
uint64_t prompt_bytes(const QwenModel& m, int card, int64_t context);

}  // namespace granite::models::qwen4exp
