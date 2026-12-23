// include/granite/core/elastic_kv.hpp - the elastic KV's base: the cells a session backs at start (more come out of the
// expert cache when a request needs them and go back when it does not).
#pragma once

#include <cstdint>

namespace granite::core {

constexpr int64_t kElasticKvBase = 32768;       ///< cells a session backs at start, with a context above it

}  // namespace granite::core
