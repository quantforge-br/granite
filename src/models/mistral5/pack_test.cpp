// src/models/mistral5/pack_test.cpp - the experts' layout: a format a layer and role, and what the reader refuses.
#include "models/mistral5/pack.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace m5 = granite::models::mistral5;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), ++failures;
}
constexpr uint64_t kBlocks = 768 * 4096 / 256;   // of a role's rows
constexpr uint64_t blob(int up, int down) { return kBlocks * (m5::expert_block_bytes(up) + m5::expert_block_bytes(down)); }
constexpr uint64_t kMx = 3342336;                // an MXFP4 expert

std::string line(int layer, int up, int down, uint64_t off, uint64_t bytes) {
    return std::to_string(layer) + " " + std::to_string(up) + " " + std::to_string(down) + " " + std::to_string(off) + " " +
           std::to_string(bytes) + "\n";
}
// Two MoE layers and an MTP one, four experts each.
bool read(const std::string& text, uint64_t bytes, std::vector<m5::ExpertLayer>& out) {
    std::string err;
    const bool ok = m5::read_experts_layout(text, 2, 3, 4, bytes, out, err);
    expect(ok == err.empty(), "an error text exactly when refused");
    return ok;
}
}  // namespace

int main() {
    std::vector<m5::ExpertLayer> l;
    const std::string head = "# layer gu_type d_type offset blob_bytes\n";
    const uint64_t a = blob(21, 18), b = blob(16, 22), at1 = 4 * a, at2 = at1 + 4 * b, total = at2 + 4 * kMx;
    const std::string first = line(0, 21, 18, 0, a), second = line(1, 16, 22, at1, b), mtp = line(2, 39, 39, at2, kMx);
    expect(read(head + first + second + mtp, total, l), "a format a layer and role");
    expect(l.size() == 3 && l[0].up_type == 21 && l[0].down_type == 18 && l[1].offset == at1 && l[1].blob_bytes == b, "its layers");
    expect(l[0].up_bytes() == kBlocks * 110 && l[1].up_bytes() == kBlocks * 66 && l[2].up_bytes() == kMx / 2, "their up rows");
    expect(read(line(0, 18, 18, 0, 2408448) + line(1, 39, 39, 4 * 2408448, kMx) + line(2, 39, 39, 4 * (2408448 + kMx), kMx),
                4 * (2408448 + 2 * kMx), l), "layers of IQ3_XXS and of MXFP4");

    const struct { const char* what; std::string text; uint64_t bytes; } bad[] = {
        {"IQ2_S up rows", line(0, 22, 18, 0, blob(22, 18)) + second + mtp, total},
        {"IQ2_XXS down rows", line(0, 21, 16, 0, blob(21, 16)) + second + mtp, total},
        {"MXFP4 in one role", line(0, 21, 39, 0, a) + second + mtp, total},
        {"another size than the types'", line(0, 21, 18, 0, b) + second + mtp, total},
        {"IQ3_S experts in the MTP layer", first + second + line(2, 21, 18, at2, a), at2 + 4 * a},
        {"a layer missing", first + mtp, total},
        {"a layer twice", first + first + second + mtp, total},
        {"a layer past the model's", first + second + mtp + line(3, 21, 18, total, a), total},
        {"a gap", first + line(1, 16, 22, at1 + 64, b) + line(2, 39, 39, at2 + 64, kMx), total + 64},
        {"another section size", first + second + mtp, total - 1},
        {"a sixth field", "0 21 18 0 " + std::to_string(a) + " 1\n" + second + mtp, total},
        {"text", head + "layers\n", 0},
    };
    for (const auto& x : bad) expect(!read(x.text, x.bytes, l), x.what);
    std::printf("mistral5_pack_test: %s\n", failures ? "failed" : "all passed");
    return failures != 0;
}
