// src/models/qwen4exp/ngram.hpp - the PLE n-gram hash and the per-layer token table.
//
// Two halves that share nothing but the row indices they exchange:
//
//   * `ngram_rows` - the hash.  Sixteen row indices per token from the token and its two predecessors, with 64-bit
//     multiply and xor.
//   * `PleTable` - the row gather.  `per_layer_token_embd.weight` is IQ4_NL or Q8_0 [rows][PLE_HEAD_DIM], a tensor of the
//     pack's gguf section. Read the table or its suffix into mapped, pinned RAM or through the file mapping.
//
// Every property of the hash has a rival reading that still gives an index in range, so each is checked observable in
// the parity test rather than trusted:
//
//   * XOR, not sum: two equal products cancel under XOR and double under a sum.
//   * `%` vocab_size, not `& (vocab_size - 1)`: the head sizes are primes, not powers of two.
//   * the EOS cut propagates FORWARD: an EOS predecessor replaces its position AND every older one.
//   * a missing predecessor is TOKEN_NULL = -1, tested as `t < 0`; token id 0 is a real token.
//   * the token's OWN id never cuts its context: only the predecessors are examined.  The image token is an ordinary id.
#pragma once

#include "granite/models/qwen4exp/kernels/ple_dev.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace granite {
class GgufFile;
}
namespace granite::core {
class LoadPlan;
}

namespace granite::models::qwen4exp {

/// The constants a pack's metadata states (`qwen4exp.ple.layer_multipliers`, `ple.head_vocab_sizes`,
/// `ple.head_offsets`, and `ple.eos_token_id` when it names one). Empty string on success, else what is missing.
std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out);

/// `mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])` in uint64.
uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n);

/// The sixteen row indices per token.
///
///   tokens  (n_tokens,)      the tokens
///   prev    (n_tokens, 2)    each token's predecessors OLDEST FIRST, TOKEN_NULL where there is none
///   out     (n_tokens, 16)   row indices into the table: heads 0..7 hash the bigram, 8..15 the trigram
void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);

/// The IQ4_NL codebook value of a 4-bit code (`kvalues_iq4nl`, no -8 offset).
int iq4nl_code(int code);

/// One row -> PLE_HEAD_DIM floats: per 32-value block an f16 scale `d`, then 16 bytes where byte j carries values j (low
/// nibble) and j + 16 (high nibble) - split halves, not interleaved; value = d * code.
void iq4nl_dequant_row(const uint8_t* row, float* out);

/// Where the table's rows are read from.  `Ram` reads the table into memory and pins it with a mapped alias, so a
/// window's rows are host memory reads and the device gather (ple_dev) can read them too; `Mmap` reads them in place
/// through the file mapping, faulted in as the hashes reach them.
enum class PleIo { Ram, Mmap };

struct PleIoOptions {
    PleIo mode = PleIo::Ram;
    /// Ram: a load plan the table's read joins, so a start reads the file in one pass; the table is filled and pinned
    /// when that plan runs.  Null: the table is read now, by a loader of its own.
    core::LoadPlan* plan = nullptr;
    /// Expose just the suffix when earlier rows already have homes on the cards. Row zero is then this file row.
    uint64_t first_row = 0;
};

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Opens `per_layer_token_embd.weight` of `path`: a GGUF, or a .granite whose gguf view is registered
    /// (ModelFile::register_gguf_view).  False with `err` when the tensor is missing, is not IQ4_NL or Q8_0 rows of
    /// PLE_HEAD_DIM, lies outside the file, or (Ram) the memory for it cannot be had or read.
    bool open(const std::string& path, std::string& err, const PleIoOptions& io = {});
    void close();
    bool is_open() const;
    uint64_t rows() const;

    /// One row -> PLE_HEAD_DIM floats; an out-of-range row reads as zeros.
    void read_row(uint32_t row, float* out) const;
    /// The rows of `n_tokens` tokens (16 each, `rows` token-major) into `out` (n_embd floats per token), flattened
    /// head-slowest: head h's values at out[h * PLE_HEAD_DIM].  Safe to call from several threads at once.
    bool gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) const;
    /// Mmap: asks the OS to start reading the rows of `n_tokens` tokens, so a later gather of them waits less.  Ram: the
    /// rows are in memory already and nothing is done.
    void prefetch_rows(const uint32_t* rows, size_t n_tokens) const;
    /// The table as host memory a device gather can read: false unless it is in RAM (Mmap mode, or not open).
    bool host_view(PleHostView& v) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace granite::models::qwen4exp
