// src/models/hy_v4_flash/pretok.hpp - the hy_v4 pre-tokenizer: the text split into the pieces BPE merges.
#pragma once

#include <cstddef>
#include <vector>

namespace granite::models::hy_v4_flash {

/// Appends the end of every piece, a byte offset, to `ends`. The release's tokenizer.json applies three expressions in
/// turn, each to what the ones before left between their matches:
///   \p{N}{1,3}
///   [CJK ideographs, hiragana, katakana]+
///   [ASCII punctuation][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
void pretok(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace granite::models::hy_v4_flash
