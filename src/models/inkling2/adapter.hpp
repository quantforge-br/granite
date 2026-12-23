// src/models/inkling2/adapter.hpp - the Inkling 2 adapter's entry points.
#pragma once

#include "pretok_cased.hpp"

#include <cstddef>
#include <vector>

namespace granite::models::inkling2 {

/// The inkling2 pre-tokenizer (OpenAI's o200k split): `ends` gets where each piece of the text ends.
inline void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

/// The checkpoint's tokenizer.json sets ignore_merges: a piece that is a vocabulary entry is that one token (337 entries
/// cannot be built from the merges).
inline constexpr bool kIgnoreMerges = true;

}  // namespace granite::models::inkling2
