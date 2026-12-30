#include "models/mistral5/edit.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace granite::models::mistral5;

namespace {
// Three unit columns per mixer. Only the last mixer can have a nonzero gain.
std::vector<uint8_t> fixture(float last_gain, const std::string& extra = {}, bool pad = true) {
    std::string header = "{";
    std::vector<float> data;
    auto tensor = [&](const std::string& name, const std::string& shape, size_t count) {
        const size_t lo = data.size() * sizeof(float);
        data.resize(data.size() + count);
        header += (lo ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":" + shape + ",\"data_offsets\":[" +
                  std::to_string(lo) + "," + std::to_string(data.size() * sizeof(float)) + "]}";
        return data.data() + data.size() - count;
    };
    for (int k = kEditFirst; k <= kEditLast; ++k) {
        float* b = tensor("B." + std::to_string(k), "[3072,3]", 3 * kEditWidth);
        b[0] = b[4] = b[8] = 1.f;
        float* s = tensor("s." + std::to_string(k), "[3]", 3);
        if (k == kEditLast) s[1] = last_gain;
    }
    header += extra + "}";
    if (pad) header.resize((header.size() + 7) / 8 * 8, ' ');
    else if (header.size() % 8 == 0) header.insert(1, 1, ' ');
    const uint64_t n = header.size();
    std::vector<uint8_t> bytes(8 + n + data.size() * sizeof(float));
    std::memcpy(bytes.data(), &n, 8);
    std::memcpy(bytes.data() + 8, header.data(), n);
    std::memcpy(bytes.data() + 8 + n, data.data(), data.size() * sizeof(float));
    return bytes;
}

int test_gains() {
    Geometry geo;
    geo.n_embd = kEditWidth;
    for (int k = 0; k < 40; ++k) {
        geo.blocks.push_back({2 * k, Kind::Gdp});
        geo.blocks.push_back({2 * k + 1, Kind::Mlp});
    }
    Edit edit;
    std::string err;
    int failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) std::printf("FAIL: %s %s\n", what, err.c_str()), ++failures;
    };
    expect(parse_edit(fixture(0.5f, {}, false), geo, "", edit, err) && !edit.data.empty(), "unpadded header");
    auto active = fixture(0.5f);
    auto zero = fixture(0.f);
    const int last = (kEditLast - kEditFirst) * kEditStride;
    expect(parse_edit(active, geo, "", edit, err) && edit.offsets.size() == geo.blocks.size() &&
           edit.offsets[2 * kEditFirst] == -1 && edit.offsets[2 * kEditLast] == last &&
           edit.offsets[2 * kEditLast + 1] == last && edit.data.size() == size_t(last + kEditStride) &&
           edit.data[last + 3 * kEditWidth + 1] == 0.5f, "one active mixer and its MLP");
    auto empty = [&] { return edit.data.empty() && edit.offsets.empty(); };
    expect(parse_edit(zero, geo, "", edit, err) && empty(), "zero gains in the file clear a previous edit");
    expect(parse_edit(zero, geo, "0.75,0,0", edit, err) && edit.offsets.size() == geo.blocks.size() &&
           edit.offsets[2 * kEditFirst] == 0 && edit.data.size() == size_t(last + kEditStride) &&
           edit.data[3 * kEditWidth] == 0.75f && edit.data[3 * kEditWidth + 1] == 0.f &&
           edit.data[3 * kEditWidth + 2] == 0.f, "a nonzero override enables only its selected column");
    expect(parse_edit(active, geo, "0", edit, err) && empty(), "zero scalar override");
    expect(parse_edit(active, geo, "", edit, err) && !empty(), "restore active edit");
    expect(parse_edit(active, geo, "0,0,0", edit, err) && empty(), "zero triple override");
    expect(!parse_edit(fixture(2.01f), geo, "0", edit, err), "invalid file gain hidden by a zero override");
    expect(!parse_edit(fixture(-0.5f), geo, "1", edit, err), "invalid file gain hidden by a nonzero override");
    expect(!parse_edit(fixture(1.f, R"(,"__metadata__":{"x":1})"), geo, "", edit, err), "non-string metadata");
    expect(!parse_edit(fixture(1.f, R"(,"__metadata__":{},"__metadata__":{})"), geo, "", edit, err), "duplicate metadata");
    zero.push_back(0);
    expect(!parse_edit(zero, geo, "", edit, err), "zero file gains still require a valid payload");
    err.clear();
    active.push_back(0);
    expect(!parse_edit(active, geo, "0", edit, err), "force-zero still validates the entire file");
    return failures != 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) return test_gains();
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s [PACK EDIT]\n", argv[0]);
        return 2;
    }
    Pack pack;
    std::string err;
    if (!open_pack(argv[1], pack, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    Edit edit;
    if (!read_edit(pack, EditOptions{argv[2], "1.0"}, edit, err)) {
        std::fprintf(stderr, "edit: %s\n", err.c_str());
        return 1;
    }
    if (edit.offsets.size() != pack.geo.blocks.size() || edit.data.empty()) {
        std::fprintf(stderr, "edit: unexpected layout\n");
        return 1;
    }
    std::printf("edit ok: %zu blocks, %zu floats\n", edit.offsets.size(), edit.data.size());
    return 0;
}
