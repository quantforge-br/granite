// src/models/muse_glimmer/edit_test.cpp - the residual edit's reader: what it takes from a file, and what it refuses.
#include "models/muse_glimmer/edit.hpp"

#include "granite/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace granite::models::muse_glimmer;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL: %s\n", what.c_str()), ++failures;
}

struct Tensor {
    std::string name, dtype = "F32", shape;
    std::vector<float> values;
    bool overlap = false;
};
float gain_of(int layer, int kind) { return 0.25f + 0.01f * (float) (2 * layer + kind); }
// A basis and a gain for every layer's attention and MLP.
std::vector<Tensor> whole() {
    std::vector<Tensor> out;
    for (int layer = 0; layer < kEditLayers; ++layer)
        for (int kind = 0; kind < 2; ++kind) {
            const std::string prefix = "V.layers." + std::to_string(layer) + (kind ? ".mlp" : ".attn");
            std::vector<float> v((size_t) kEditWidth, 0.f);
            v[(size_t) (2 * layer + kind)] = 1.f;
            out.push_back({prefix + ".V", "F32", "[6656,1]", std::move(v)});
            out.push_back({prefix + ".s", "F32", "[1]", {gain_of(layer, kind)}});
        }
    return out;
}
void write(const std::string& path, const std::vector<Tensor>& tensors, size_t cut = 0, const std::string& fields = "", bool pad = true) {
    std::string header = "{" + fields, data;
    for (const Tensor& t : tensors) {
        const size_t bytes = t.values.size() * sizeof(float);
        if (!t.overlap) data.append(reinterpret_cast<const char*>(t.values.data()), bytes);
        const size_t lo = data.size() - bytes;
        header += (lo ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape + ",\"data_offsets\":[" +
                  std::to_string(lo) + "," + std::to_string(lo + bytes) + "]}";
    }
    header += "}";
    if (pad) header.resize((header.size() + 7) / 8 * 8, ' ');
    else if (header.size() % 8 == 0) header.insert(1, 1, ' ');
    const uint64_t n = header.size();
    std::string file(reinterpret_cast<const char*>(&n), sizeof n);
    file += header + data;
    file.resize(file.size() - cut);
    std::ofstream(path, std::ios::binary) << file;
}
}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("muse_glimmer_edit_test_" + std::to_string(granite::platform::process_id()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "edit.safetensors").string();
    Pack pack;
    pack.geo.n_embd = kEditWidth;
    pack.geo.n_layers = kEditLayers;
    Edit edit;
    std::string err;
    const auto read = [&](const std::string& strength) {
        err.clear();
        const bool ok = read_edit(pack, EditOptions{path, strength}, edit, err);
        expect(ok == err.empty(), "an error text exactly when refused");
        return ok;
    };
    // the gain of a layer's attention (kind 0) or MLP (kind 1), after its basis
    const auto gain = [&](int layer, int kind) { return edit.data[(size_t) (layer * kEditStride + kind * (kEditWidth + 1) + kEditWidth)]; };

    const auto all_gains = [&](float expected) {
        if (edit.data.size() != (size_t) kEditLayers * kEditStride) return false;
        for (int layer = 0; layer < kEditLayers; ++layer)
            for (int kind = 0; kind < 2; ++kind)
                if (gain(layer, kind) != expected) return false;
        return true;
    };
    const auto matches = [&](const std::vector<Tensor>& file) {
        if (edit.data.size() != (size_t) kEditLayers * kEditStride) return false;
        for (int layer = 0; layer < kEditLayers; ++layer)
            for (int kind = 0; kind < 2; ++kind) {
                const size_t i = (size_t) (2 * layer + kind) * 2;
                const float* v = edit.data.data() + layer * kEditStride + kind * (kEditWidth + 1);
                if (gain(layer, kind) != file[i + 1].values[0] ||
                    !std::equal(file[i].values.begin(), file[i].values.end(), v)) return false;
            }
        return true;
    };

    const auto original = whole();
    write(path, original);
    expect(read("") && matches(original), "every basis and gain in its place");
    expect(read("0.5") && all_gains(0.5f), "a strength stands for every gain");
    expect(read("0") && edit.data.empty(), "a strength of 0 is no edit");
    write(path, original, 0, "", false);
    expect(read("") && matches(original), "unpadded header");
    auto mixed = original;
    mixed[1].values[0] = -0.f;
    mixed[3].values[0] = 2.f;
    mixed[7].values[0] = 0.f;
    mixed[2].values[1] = 1.00004f;
    mixed.push_back({"layers.0.B", "F32", "[6656,1]", std::vector<float>(kEditWidth, 0.f)});
    mixed.back().values.back() = 1.f;
    write(path, mixed, 0, R"("__metadata__":{"format":"pt"},)");
    expect(read("") && matches(mixed), "mixed gains and an auxiliary tensor");
    std::vector<float> vectors((size_t) kEditLayers * 2 * kEditWidth);
    float scale = -1.f;
    expect(!edit.basis(vectors.data(), 0, 0, scale) && scale == 0.f, "attention disabled");
    expect(edit.basis(vectors.data(), 0, 1, scale) == vectors.data() + kEditWidth && scale == 2.f, "MLP alone");
    expect(edit.basis(vectors.data(), 1, 0, scale) == vectors.data() + 2 * kEditWidth && scale == gain_of(1, 0),
           "attention alone");
    expect(!edit.basis(vectors.data(), 1, 1, scale) && scale == 0.f, "MLP disabled");
    auto zeros = original;
    for (size_t i = 1; i < zeros.size(); i += 2) zeros[i].values[0] = 0.f;
    write(path, zeros);
    scale = -1.f;
    expect(read("") && edit.data.empty() && !edit.basis(nullptr, 0, 0, scale) && scale == 0.f, "all gains zero");
    expect(read("2") && all_gains(2.f), "a strength replaces even zero gains");
    expect(!read_edit(pack, {"", "1"}, edit, err) && !err.empty() && edit.data.empty(), "a strength alone");
    for (const char* bad : {"x", "0.5x", "-0.5", "2.5", "nan", "inf"}) expect(!read(bad), std::string("a strength of ") + bad);
    pack.geo.n_layers = kEditLayers - 1;
    expect(!read(""), "a model of other layers");
    pack.geo.n_layers = kEditLayers;

    const auto refused = [&](const char* what, const std::function<void(std::vector<Tensor>&)>& change) {
        std::vector<Tensor> t = whole();
        change(t);
        write(path, t);
        expect(!read("") && !read("0.5") && !read("0"), what);
    };
    refused("a tensor that is missing", [](auto& t) { t.pop_back(); });
    refused("a tensor of another type", [](auto& t) { t[0].dtype = "I32"; });
    refused("a basis of another shape", [](auto& t) { t[0].shape = "[1,6656]"; });
    refused("a basis shorter than its shape", [](auto& t) { t[0].values.pop_back(); });
    refused("a value that is not finite", [](auto& t) { t[2].values[7] = std::numeric_limits<float>::quiet_NaN(); });
    refused("a basis of zeros", [](auto& t) { std::fill(t[4].values.begin(), t[4].values.end(), 0.f); });
    refused("a non-unit basis with zero gain", [](auto& t) { t[0].values[0] = 1.00006f; t[1].values[0] = 0.f; });
    refused("a negative gain", [](auto& t) { t[1].values[0] = -0.01f; });
    refused("an excessive gain", [](auto& t) { t.back().values[0] = 2.01f; });
    refused("a NaN gain", [](auto& t) { t[3].values[0] = std::numeric_limits<float>::quiet_NaN(); });
    refused("an infinite gain", [](auto& t) { t[3].values[0] = std::numeric_limits<float>::infinity(); });
    refused("a gain of another shape", [](auto& t) { t[1].shape = "[1,1]"; });
    refused("an extra writer", [](auto& t) { t.push_back({"V.layers.52.attn.s", "F32", "[1]", {1.f}}); });
    refused("a gain overlapping a vector", [](auto& t) { t[1].overlap = true; });
    refused("a truncated auxiliary tensor", [](auto& t) { t.push_back({"aux", "F32", "[2]", {1.f}}); });
    refused("an overflowing shape", [](auto& t) { t.push_back({"aux", "F32", "[4194304,4194304,4194304]", {1.f}}); });
    write(path, original, 0, R"("V.layers.0.attn.s":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)");
    expect(!read(""), "a duplicate tensor name");
    write(path, original, 0, R"("__metadata__":{"version":1},)");
    expect(!read(""), "non-string metadata");
    write(path, whole());
    std::ofstream(path, std::ios::binary | std::ios::app) << "extra";
    expect(!read(""), "trailing data");
    write(path, whole(), 4);
    expect(!read(""), "a file cut short");
    std::ofstream(path, std::ios::binary) << "short";
    expect(!read(""), "a file with no header");
    std::filesystem::remove_all(dir);
    expect(!read("") && !read("0"), "a file that is not there");
    expect(read_edit(pack, {}, edit, err) && edit.data.empty(), "no file is no edit");
    if (!failures) std::printf("ok\n");
    return failures ? 1 : 0;
}
