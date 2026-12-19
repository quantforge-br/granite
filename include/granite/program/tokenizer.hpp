// include/granite/program/tokenizer.hpp - the byte-level BPE tokenizer the engine runs on request text.
//
// Tables load from the pack's tokenizer files (vocab.json, merges.txt, token_type.json). encode() splits the text at
// special-token literals, pre-tokenizes the plain spans with the qwen35 rules, and merges each piece by lowest rank
// first. The ids equal tools/tokenizer.py's. Nothing here knows a GPU or an OS. One thread encodes at a time.
#pragma once

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace granite::program {

class Tokenizer {
public:
    /// A byte range of the text in which special-token literals stay ordinary text.
    struct Span {
        size_t begin = 0;
        size_t end = 0;
    };

    /// `vocab_json` is {"token text": id}, `merges_txt` one "left right" pair per line, best rank first, `types_json`
    /// one type per id (3 control, 4 user-defined). False with `err` on a malformed table.
    /// The rule that splits text into pieces: byte offsets of the pieces' ends. Set before encode().
    using PreTokenize = void (*)(const char* text, size_t size, std::vector<size_t>& ends);
    void set_pretokenize(PreTokenize fn) { pretokenize_ = fn; }
    /// A piece that is itself a vocabulary entry becomes that token whole, not merged from its bytes (Hugging Face
    /// BPE's ignore_merges). Set before load().
    void set_ignore_merges(bool on) { ignore_merges_ = on; }

    bool load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json, std::string& err);
    bool loaded() const { return !raw_.empty(); }
    size_t vocab_size() const { return raw_.size(); }

    /// Tokenizes UTF-8 `text` into `out`. Type-4 literals always become their token, type-3 ones only with
    /// `parse_special`; a literal that starts inside a `plain` span is text. False with `err` if a piece cannot be built
    /// from the vocabulary. A long span between literals that the last call read at the same place keeps its tokens: a
    /// conversation's next prompt repeats its last one.
    bool encode(std::string_view text, bool parse_special, const std::vector<Span>& plain, std::vector<int32_t>& out,
                std::string& err);

    /// The raw bytes one token stands for (empty for an id without a token).
    const std::string& token_bytes(int32_t id) const { return raw_[(size_t) id]; }

private:
    struct Merge {
        uint64_t key = ~0ull;
        uint32_t rank = 0;
        int32_t result = -1;
    };
    struct Literal {
        std::string text;
        int32_t id = -1;
        bool control = false;   // type 3: a literal only when parse_special is set
    };
    static constexpr size_t kFewFirsts = 4;
    struct LiteralSet {
        std::vector<Literal> lits;
        std::vector<uint32_t> by_first[256];   // indexes into lits, longest first
        bool first[256] = {};
        std::vector<uint8_t> few;              // the distinct first bytes, when at most kFewFirsts of them
        std::bitset<65536> pair;               // the first two bytes some literal starts with (any second, for one byte)
    };
    struct Kept {   // a plain span of the last text with long spans, and the tokens it gave (in kept_ids_)
        size_t begin = 0, end = 0, ids = 0, n_ids = 0;
    };
    struct MemoEntry {
        uint64_t hash = 0;
        uint32_t key_off = 0, key_len = 0, ids_off = 0, ids_len = 0;   // key_len 0: empty slot
    };

    int32_t find_merge(int32_t left, int32_t right, uint32_t& rank) const;
    bool merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err);
    bool encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err);
    void memo_grow();
    static void build_literals(LiteralSet& set, const std::vector<Literal>& all);

    std::vector<std::string> raw_;          // token id -> bytes
    int32_t byte_id_[256];                  // byte -> its single-byte token, or -1
    std::vector<Merge> merges_;             // open addressing, power-of-two size
    uint64_t merge_mask_ = 0;
    LiteralSet always_, all_;               // type 4 only, and types 3 and 4

    std::vector<MemoEntry> memo_;
    size_t memo_used_ = 0;
    std::string memo_keys_;
    std::vector<int32_t> memo_ids_;

    std::string kept_text_;
    std::vector<Kept> kept_, kept_next_;
    std::vector<int32_t> kept_ids_;

    PreTokenize pretokenize_ = nullptr;
    bool ignore_merges_ = false;
    std::unordered_map<std::string_view, int32_t> whole_;   // with ignore_merges: a plain entry's bytes (in raw_) -> its id
    // scratch for the pre-tokenizer and the merger, kept between calls
    std::vector<size_t> ends_;
    std::vector<int32_t> sym_;
    std::vector<uint32_t> rank_;
};

}  // namespace granite::program
