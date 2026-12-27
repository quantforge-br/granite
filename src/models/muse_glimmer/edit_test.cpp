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
void write(const std::string& path, const std::vector<Tensor>& tensors, size_t cut = 0) {
    std::string header = "{", data;
    for (const Tensor& t : tensors) {
        const size_t lo = data.size(), bytes = t.values.size() * sizeof(float);
        data.append(reinterpret_cast<const char*>(t.values.data()), bytes);
        header += (lo ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape + ",\"data_offsets\":[" +
                  std::to_string(lo) + "," + std::to_string(lo + bytes) + "]}";
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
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

    write(path, whole());
    expect(read("") && edit.data.size() == (size_t) kEditLayers * kEditStride, "a whole file");
    bool placed = edit.data.size() == (size_t) kEditLayers * kEditStride;
    for (int layer = 0; placed && layer < kEditLayers; ++layer)
        for (int kind = 0; kind < 2; ++kind) {
            const float* v = edit.data.data() + layer * kEditStride + kind * (kEditWidth + 1);
            placed = placed && gain(layer, kind) == gain_of(layer, kind) && v[2 * layer + kind] == 1.f &&
                     std::count(v, v + kEditWidth, 0.f) == kEditWidth - 1;
        }
    expect(placed, "every basis and gain in its place");
    expect(read("0.5") && gain(0, 0) == 0.5f && gain(kEditLayers - 1, 1) == 0.5f, "a strength stands for every gain");
    expect(read("0") && edit.data.empty(), "a strength of 0 is no edit");
    for (const char* bad : {"x", "0.5x", "-0.5", "2.5", "nan", "inf"}) expect(!read(bad), std::string("a strength of ") + bad);
    pack.geo.n_layers = kEditLayers - 1;
    expect(!read(""), "a model of other layers");
    pack.geo.n_layers = kEditLayers;

    const auto refused = [&](const char* what, const std::function<void(std::vector<Tensor>&)>& change) {
        std::vector<Tensor> t = whole();
        change(t);
        write(path, t);
        expect(!read(""), what);
    };
    refused("a tensor that is missing", [](auto& t) { t.pop_back(); });
    refused("a tensor of another type", [](auto& t) { t[0].dtype = "I32"; });
    refused("a basis of another shape", [](auto& t) { t[0].shape = "[1,6656]"; });
    refused("a basis shorter than its shape", [](auto& t) { t[0].values.pop_back(); });
    refused("a value that is not finite", [](auto& t) { t[2].values[7] = std::numeric_limits<float>::quiet_NaN(); });
    refused("a basis of zeros", [](auto& t) { std::fill(t[4].values.begin(), t[4].values.end(), 0.f); });
    write(path, whole(), 4);
    expect(!read(""), "a file cut short");
    std::ofstream(path, std::ios::binary) << "short";
    expect(!read(""), "a file with no header");
    std::filesystem::remove_all(dir);
    expect(!read(""), "a file that is not there");
    expect(read_edit(pack, {}, edit, err) && edit.data.empty(), "no file is no edit");
    if (!failures) std::printf("ok\n");
    return failures ? 1 : 0;
}
