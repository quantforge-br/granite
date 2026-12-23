// src/core/expert_profile.cpp - see expert_profile.hpp.
#include "granite/core/expert_profile.hpp"

#include <cstdio>
#include <cstring>

namespace granite::core {

bool read_expert_profile(const FileRange& range, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    const std::string& path = range.path;
    std::vector<uint8_t> raw_file;
    std::string rerr;
    if (!read_range(range, raw_file, rerr)) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    size_t at = 0;
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (raw_file.size() - at < sizeof hdr) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    std::memcpy(hdr, raw_file.data() + at, sizeof hdr);
    at += sizeof hdr;
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0) {
        if (raw_file.size() - at < raw.size() * 2) {
            err = "read_expert_profile: the ranked list is truncated";
            return false;
        }
        std::memcpy(raw.data(), raw_file.data() + at, raw.size() * 2);
    }
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    (void) version;   // a future format bumps it; the layout check above is what protects this reader today
    return true;
}

}  // namespace granite::core
